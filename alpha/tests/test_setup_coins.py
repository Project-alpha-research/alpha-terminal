"""A setup on all coins, also those that left: `setup_many(group="crypto-wide")`.

Every coin here is made up and written as the files on the owner's Mac are. A coin opens at 100 on
each bar, so what a match returned can be read from its exit alone.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.markets.bars import CleanBars, Pacer
from alpha_terminal.markets.universe import Market
from alpha_terminal.paths import state_dir
from alpha_terminal.research import coins as coins_module
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.research.crypto_wide import JOINED, wide_panel
from alpha_terminal.setup_lab import SetupLabError, setup_many, study
from alpha_terminal.setup_lab import many as many_module
from alpha_terminal.terminal_api import TerminalApi

SETUP_VOLUME = 7.0
DAY = 86400
# Printed by `setup_many(rule, group="crypto", name="pullback")` before the wide group was added.
CRYPTO_TEXT = (
    'Setup on many markets "pullback": daily bars 2020-01-01 to 2021-02-03, each group '
    "apart. Entry: next bar's open. Costs: 0.10% a side (default).\n"
    "random = mean of random dates on the same markets; diff = mean less random, with its "
    "95% range; above = share of these markets whose mean is above their own random dates, "
    "about half by luck alone.\n"
    "Rows on the same days are one event, so whole blocks of days are drawn again. With few"
    " blocks the true range is wider.\n"
    "coins (2 read)\n"
    "h=5 n=14 (2 markets, 7 weeks) mean +4.80% random -0.11% diff +4.91% (+4.91% to +4.91%,"
    " 7 blocks) above 50%\n"
    "  diff earlier +4.91% n=10 | recent +4.91% n=4\n"
    "h=20 n=14 (2 markets, 7 weeks) mean -0.20% random -0.11% diff -0.09% (-0.09% to "
    "-0.09%, 7 blocks) above 0%\n"
    "  diff earlier -0.09% n=10 | recent -0.09% n=4\n"
    "  diff by year, h=5: 2020 +4.91% n=14\n"
    "lost money after costs: coins h=20\n"
    "Markets read: 2. Skipped: none.\n"
    "Library's last day: 2021-02-03. UTC days; stock lists hold survivors only.\n"
    "Recorded as run 1, 4 tries (2 markets, 2 horizons)."
)


def bars(count: int, matches: tuple[int, ...] = (), closes: dict | None = None) -> pd.DataFrame:
    """100 on every bar except `closes`; the volume marks the bars with the made-up setup."""
    volume, close = np.full(count, 1000.0), np.full(count, 100.0)
    volume[list(matches)] = SETUP_VOLUME
    for bar, price in (closes or {}).items():
        close[bar] = price
    return pd.DataFrame({"open": 100.0, "high": 120.0, "low": 40.0, "close": close, "vol": volume})


def rule(df: pd.DataFrame) -> pd.Series:
    return df.volume == SETUP_VOLUME


@pytest.fixture
def store(state: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Writes made-up coins as the monthly files; each starts on 2020-01-01."""
    root = tmp_path / "data" / "crypto-wide"
    monkeypatch.setenv("ALPHA_DATA_DIR", str(root.parent))
    links = {
        "added": [{"for_old_pair": "OCEANUSDT", "instrument": "FETUSDT"}],
        "already_in_store_as_successor": {},
    }

    def write(coins: dict[str, pd.DataFrame]) -> None:
        (state_dir() / "bars" / JOINED).unlink(missing_ok=True)
        (root / "crypto" / "manifests").mkdir(parents=True, exist_ok=True)
        (root / "bulk").mkdir(exist_ok=True)
        (root / "UNIVERSE-ADDITIONS-2026-11-17.json").write_text(json.dumps(links))
        for pair, frame in coins.items():
            days = pd.date_range("2020-01-01", periods=len(frame), tz="UTC")
            table = frame.rename(columns={"vol": "base_volume"}).assign(open_time=days)
            table.to_parquet(root / "bulk" / pair)
            told = {
                "artifact_kind": "normalized",
                "artifact_key": pair,
                "dataset": {"instrument": pair},
            }
            (root / "crypto" / "manifests" / f"{pair}.json").write_text(json.dumps(told))

    return write


def wide(horizons: tuple[int, ...] = (5,), **options):
    return setup_many(rule, group="crypto-wide", horizons=horizons, **options)


def returns(result, horizon: int = 5) -> dict[str, list[float]]:
    return {m["symbol"]: m["horizons"][horizon]["returns"] for m in result.data["per_market"]}


def test_a_match_near_the_end_of_a_coin_that_left_exits_at_its_last_close(store) -> None:
    # The last bar of GONE is bar 59: 56 is 3 bars before it, and 59 has no next open.
    store({"GONEUSDT": bars(60, (20, 56), {59: 50.0}), "BTCUSDT": bars(100, (20, 96))})
    result = wide()
    found = returns(result)
    assert found["GONEUSDT"] == pytest.approx([-0.002, -0.502])
    assert found["BTCUSDT"] == pytest.approx([-0.002])  # bar 96 is not complete yet, as before
    sides = result.data["groups"]["crypto"]["sides"][5]
    assert (sides["trading"]["n"], sides["trading"]["markets"]) == (1, 1)
    assert sides["trading"]["mean"] == pytest.approx(-0.002)
    # -0.2%, -100.2% and the -0.2% of the coin that trades.
    assert sides["total_loss"]["n"] == 3
    assert sides["total_loss"]["mean"] == pytest.approx((-0.002 - 1.002 - 0.002) / 3)
    assert sides["past_end"] == 1


def test_a_match_on_the_last_bar_of_a_coin_that_left_has_no_entry(store) -> None:
    store({"GONEUSDT": bars(60, (20, 59), {59: 50.0}), "BTCUSDT": bars(100)})
    result = wide()
    assert returns(result)["GONEUSDT"] == pytest.approx([-0.002])
    assert result.data["groups"]["crypto"]["sides"][5]["past_end"] == 0


def test_a_horizon_that_ends_on_the_last_bar_is_no_total_loss(store) -> None:
    store({"GONEUSDT": bars(60, (54,), {59: 50.0}), "BTCUSDT": bars(100)})
    result = wide()
    side = result.data["groups"]["crypto"]["sides"][5]
    assert (side["past_end"], side["total_loss"]["mean"]) == (0, pytest.approx(-0.502))


def test_a_coin_that_merged_exits_at_its_last_close_and_is_no_total_loss(store) -> None:
    store({"OCEANUSDT": bars(60, (56,), {59: 50.0}), "FETUSDT": bars(100)})
    result = wide()
    assert returns(result)["OCEANUSDT"] == pytest.approx([-0.502])
    side = result.data["groups"]["crypto"]["sides"][5]
    assert (side["past_end"], side["total_loss"]["mean"]) == (0, pytest.approx(-0.502))
    assert side["trading"]["n"] == 0


def test_a_match_near_the_end_of_a_coin_that_left_was_open_on_a_jump_after_it(store) -> None:
    # Each match is 3 bars before the last bar; only the coin that left has an exit there.
    store(
        {
            "GONEUSDT": bars(60, (56,), {58: 40.0, 59: 40.0}),
            "BTCUSDT": bars(100, (96,), {98: 40.0, 99: 40.0}),
        }
    )
    text = str(wide())
    assert "GONEUSDT (-60% on 2020-02-28, a match was open)" in text
    assert "BTCUSDT (-60% on 2020-04-08)" in text


def test_the_random_dates_of_a_coin_that_left_use_the_same_exits(store) -> None:
    # With a warm-up of 55 the usable bars are 55 to 58, and all of them exit at 50.
    store({"GONEUSDT": bars(60, (56,), {59: 50.0}), "BTCUSDT": bars(100)})
    result = wide(warmup=55)
    group = result.data["groups"]["crypto"]
    assert group["horizons"][5]["random_mean"] == pytest.approx(-0.502)
    assert group["sides"][5]["total_loss"]["random_mean"] == pytest.approx(-1.002)


def test_the_option_only_adds_bars_near_the_end() -> None:
    frame = bars(60, closes={52: 110.0, 59: 50.0}).rename(columns={"vol": "volume"})
    plain = study.forward_returns(frame, 3, 5, 0.1)
    ended = study.forward_returns(frame, 3, 5, 0.1, ended=True)
    assert ended[0].tolist() == list(range(3, 59))  # one unbroken run to the last bar but one
    assert ended[1][: len(plain[1])].tolist() == plain[1].tolist()
    ts = np.arange(60) * DAY
    matches = [20, 49, 59]
    rows = [study.horizon_figures(ts, matches, usable, 5, "x") for usable in (plain, ended)]
    assert [(row["n"], row["too_recent"]) for row in rows] == [(2, 1), (2, 1)]
    near = study.horizon_figures(ts, [20, 56], ended, 5, "x")
    assert (near["n"], near["mean"]) == (2, pytest.approx((-0.002 - 0.502) / 2))
    assert study.horizon_figures(ts, [20, 56], plain, 5, "x")["n"] == 1


def test_a_horizon_longer_than_the_coin_still_exits_at_the_last_close(store) -> None:
    store({"GONEUSDT": bars(8, (2,), {7: 50.0}), "BTCUSDT": bars(100)})
    assert returns(wide((20,)), 20)["GONEUSDT"] == pytest.approx([-0.502])


def test_the_text_sets_the_three_side_by_side_and_says_what_the_files_hold(store) -> None:
    store({"GONEUSDT": bars(60, (20, 56), {59: 50.0}), "BTCUSDT": bars(100, (20, 96))})
    text = str(wide((5, 20), name="pullback"))
    assert "\nall coins (2 read)\n" in text
    assert text.count("  coins that still trade: n=1 mean -0.20% diff") == 2
    assert "  all coins, total loss on 1 match: n=3 mean -33.53% diff" in text
    assert (
        "Only pairs that began on Binance by August 2020. Files end on 9 April 2020. Coins that "
        "left may still trade elsewhere, so a total loss is harsher than life."
    ) in text
    assert "stock lists" not in text
    assert len(text) < 3000


@pytest.mark.parametrize("jump", [1.0, 2.0])
def test_a_long_answer_on_many_coins_keeps_every_row_and_stays_short(store, jump: float) -> None:
    def walk(seed: int) -> pd.DataFrame:
        count = 1200 if seed % 2 else 1000 + seed
        close = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.05, count)))
        close[500:] *= jump
        return bars(count).assign(open=np.r_[100.0, close[:-1]], close=close)

    store({"BTCUSDT": bars(1200), **{f"C{seed}USDT": walk(seed) for seed in range(40)}})
    horizons = (1, 3, 5, 10, 20)
    # A rule that reads the next bar also fills the text with look-ahead sentences.
    result = setup_many(
        lambda df: df.close.shift(-1) > df.close * 1.09,
        group="crypto-wide",
        horizons=horizons,
        name="n" * 60,
    )
    text = str(result)
    assert len(text) < 3000
    assert text.count("  coins that still trade: n=") == 5
    assert text.count("  all coins, total loss on ") == 5
    assert "The lines by calendar year are left out" in text
    assert "So are the earlier and recent diffs of the coins that still trade" in text
    assert "Look-ahead suspected" in text
    assert ("40 of 41 markets have a one-day move" in text) == (jump == 2.0)
    assert ("The markets are named in .data." in text) == (jump == 2.0)


def test_one_call_reads_the_panel_once_and_is_one_row_without_more_tries(
    store, monkeypatch: pytest.MonkeyPatch
) -> None:
    store({"GONEUSDT": bars(60, (56,)), "BTCUSDT": bars(100, (20,)), "FETUSDT": bars(100)})
    loads = []
    monkeypatch.setattr(many_module, "wide_panel", lambda: loads.append(1) or wide_panel())
    monkeypatch.setattr(coins_module, "wide_panel", lambda: pytest.fail("loaded again"))
    text = str(wide((5, 20), name="pullback"))
    assert loads == [1]
    (row,) = read_rows()
    assert (row["kind"], row["variants"]) == ("setup_many", 6)
    assert row["options"]["group"] == "crypto-wide"
    assert "Recorded as run 1, 6 tries (3 markets, 2 horizons)." in text


def test_later_bars_change_no_earlier_match_and_no_earlier_return(store) -> None:
    def jumped(df: pd.DataFrame) -> pd.Series:
        return df.close > df.close.shift(1) * 1.03

    def walk(seed: int) -> pd.DataFrame:
        close = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.02, 600)))
        return bars(600).assign(open=np.r_[100.0, close[:-1]], close=close)

    before = walk(3)
    after = pd.concat([before[:401], walk(4)[401:]])
    found = []
    for frame in (before, after):
        store({"GONEUSDT": frame, "BTCUSDT": bars(700)})
        result = setup_many(jumped, group="crypto-wide", warmup=3)
        found.append(next(m for m in result.data["per_market"] if m["symbol"] == "GONEUSDT"))
    one, two = found
    assert one["match_bars"] != two["match_bars"]
    assert [b for b in one["match_bars"] if b <= 400] == [b for b in two["match_bars"] if b <= 400]
    for h in (5, 20):
        kept = sum(b + h <= 400 for b in one["match_bars"])
        assert kept > 5
        assert one["horizons"][h]["returns"][:kept] == two["horizons"][h]["returns"][:kept]


def fill_library() -> None:
    gains = tuple(range(50, 351, 50))
    closes = {gain + 5: 110.0 for gain in gains}
    frames = {
        Market("C0/USD", "crypto"): bars(400, gains, closes),
        Market("C1/USD", "crypto"): bars(400, (*gains, 397)),
        Market("S0", "stock"): bars(400, gains),
    }
    known = {
        market: CleanBars(
            frame.rename(columns={"vol": "volume"}).set_index(
                pd.date_range("2020-01-01", periods=400)
            ),
            0,
            {},
        )
        for market, frame in frames.items()
    }
    last = pd.Timestamp("2020-01-01") + timedelta(days=400)
    refresh(TerminalApi(), list(known), Pacer(), today=last.date(), known=known)


def test_the_groups_of_the_library_are_as_before(store) -> None:
    store({"GONEUSDT": bars(60, (56,)), "BTCUSDT": bars(100)})
    fill_library()
    assert str(setup_many(rule, group="crypto", name="pullback")) == CRYPTO_TEXT
    every = setup_many(rule)
    assert {m["symbol"] for m in every.data["per_market"]} == {"C0/USD", "C1/USD", "S0"}
    with pytest.raises(SetupLabError, match="all, stocks, coins, crypto-wide"):
        setup_many(rule, group="moon")
