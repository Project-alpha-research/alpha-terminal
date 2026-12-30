"""The ranking question on the coins that left too. Every panel is made up here.

Thirty coins stay flat at 100 unless a test says otherwise. Expected values are worked out by hand.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.markets.universe import Market
from alpha_terminal.research import crypto_wide, panel_coins, panel_stats
from alpha_terminal.research.crypto_wide import LEFT, MERGED_WORD, TRADING, Coin, WidePanel
from alpha_terminal.research.panel_test import PanelTestError, panel_test

pytestmark = pytest.mark.usefixtures("state")

L = 60  # the row of a leaving coin's last bar
DAYS = 100


def coins_panel(close: pd.DataFrame, merged: tuple[str, ...] = ()) -> WidePanel:
    """Opens at the close of the day before, except on a first bar; a coin ends at its last bar."""
    before = close.shift(1)
    opens = before.where(before.notna(), close).where(close.notna())
    about = {}
    for name in close.columns:
        first, last = close[name].first_valid_index(), close[name].last_valid_index()
        ended = MERGED_WORD if name in merged else LEFT
        about[name] = Coin(first, last, TRADING if last == close.index[-1] else ended, ())
    return WidePanel(
        open=opens,
        high=close,
        low=close,
        close=close,
        volume=close * 0 + 1000,
        markets=tuple(Market(name, "crypto") for name in close.columns),
        missing=(),
        short=(),
        coins=about,
    )


def flat(coins: int = 30, days: int = DAYS) -> pd.DataFrame:
    index = pd.date_range("2021-01-01", periods=days, freq="D")
    return pd.DataFrame(100.0, index=index, columns=[f"C{i:02d}" for i in range(coins)])


def leaving(names: list[str], price: float) -> pd.DataFrame:
    """The coins of `names` close their last day, row L, at `price`."""
    close = flat()
    close.loc[close.index[L], names] = price
    close.loc[close.index[L + 1] :, names] = np.nan
    return close


def test_a_coin_that_ends_keeps_its_last_return() -> None:
    panel = coins_panel(leaving(["C00"], 50.0))

    found = panel_stats.forward_returns(panel.open, 5, panel.close)
    lost = panel_coins.with_total_loss(found, panel, 5)

    assert found["C00"].iloc[L - 5 : L].tolist() == [-0.5] * 5
    assert lost["C00"].iloc[L - 5 : L].tolist() == [-1.0] * 5
    # Row L-6 leaves at the open of row L, which was still 100.
    assert (found["C00"].iloc[L - 6], lost["C00"].iloc[L - 6]) == (0.0, 0.0)
    assert found["C00"].iloc[L:].isna().all()  # no entry
    assert lost["C00"].iloc[L:].isna().all()
    assert panel_stats.forward_returns(panel.open, 5)["C00"].iloc[L - 5 :].isna().all()
    # The exit of the last rows lies in the future, also for the coins that still trade.
    assert found["C01"].iloc[-6:].isna().all()
    assert found["C01"].iloc[:-6].eq(0.0).all()


def test_a_horizon_of_one_day_leaves_at_the_close_of_the_entry_day() -> None:
    panel = coins_panel(leaving(["C00"], 50.0))
    found = panel_stats.forward_returns(panel.open, 1, panel.close)["C00"]
    assert found.iloc[L - 2 : L].tolist() == [0.0, -0.5]
    assert found.iloc[L:].isna().all()


def test_a_gap_is_an_exit_at_the_last_close_and_no_total_loss() -> None:
    close = flat()
    close.iloc[L, 0] = 80.0
    close.iloc[L + 1 : L + 11, 0] = np.nan
    panel = coins_panel(close)

    found = panel_stats.forward_returns(panel.open, 5, panel.close)

    assert found["C00"].iloc[L - 5 : L].tolist() == pytest.approx([-0.2] * 5)
    assert found["C00"].iloc[L : L + 10].isna().all()
    pd.testing.assert_frame_equal(panel_coins.with_total_loss(found, panel, 5), found)
    # The same coin that leaves for good later: its gap is still no loss.
    close.iloc[-10:, 0] = np.nan
    panel = coins_panel(close)
    lost = panel_coins.with_total_loss(found, panel, 5)
    assert lost["C00"].iloc[L - 5 : L].tolist() == pytest.approx([-0.2] * 5)


def fixed(panel: WidePanel):
    """C00 is always the best and the last coin the worst."""
    order = -np.arange(len(panel.close.columns), dtype=float)
    return lambda p: p.close * 0 + order


def read(panel: WidePanel, factor=None, horizon: int = 5) -> dict:
    return panel_test(
        factor or fixed(panel), name="made up", horizon=horizon, asset_class="crypto-wide",
        panel=panel,
    )  # fmt: skip


def line(text: str, name: str) -> list[str]:
    (found,) = [row for row in text.splitlines() if row.startswith(name + "  ")]
    return found.removeprefix(name).split()


GONE = [f"C{i:02d}" for i in range(6)]
# The factor is there from row 0, so the rebalance days are the rows 0, 5, ... 90: 19 periods.
# A coin that ends at row 60 is bought for the last time on row 55 (entry on row 56, exit on 61).
PERIODS = 19
YEARS = 365.25 / 5


def yearly(growth: float) -> float:
    return (growth ** (YEARS / PERIODS) - 1) * 100


def test_coins_that_fall_and_leave_count_in_the_main_line_only() -> None:
    result = read(coins_panel(leaving(GONE, 1.0)))
    r = result["readings"]

    # Row 55: six of the ten coins of the top third lose 99%: -59.4%; all 30 coins: -19.8%.
    first_cost, later = 0.002 * 1.0, 0.002 * 4 / 8
    # Top on row 55: C00 to C09. On row 60: C06 to C13, of which C10 to C13 are new.
    top = (1 - first_cost) * (1 - 0.594) * (1 - later)
    every = 1 - 0.198
    assert r["alphaPanelPeriods"] == PERIODS
    assert r["alphaPanelTopMeanPct"] == pytest.approx(-59.4 / PERIODS)
    assert r["alphaPanelTopReturnPerYearPct"] == pytest.approx(yearly(top))
    spread = yearly(top) - yearly(every)
    assert r["alphaPanelTopMinusAllPerYearPct"] == pytest.approx(spread)

    # The 24 coins that still trade never move; the top third pays once for its 8 names.
    lived = yearly(1 - first_cost)
    assert r["alphaPanelTradingTopReturnPerYearPct"] == pytest.approx(lived)
    assert r["alphaPanelTradingTopMinusAllPerYearPct"] == pytest.approx(lived)
    assert r["alphaPanelTradingLessAllTopPoints"] == pytest.approx(lived - yearly(top))
    assert r["alphaPanelTradingLessAllTopPoints"] > 0
    assert r["alphaPanelTradingLessAllSpreadPoints"] == pytest.approx(lived - spread)

    # Total loss: -100% in place of -99% for the six.
    worst = (1 - first_cost) * (1 - 0.6) * (1 - later)
    assert r["alphaPanelTotalLossTopMeanPct"] == pytest.approx(-60 / PERIODS)
    assert r["alphaPanelTotalLossTopReturnPerYearPct"] == pytest.approx(yearly(worst))
    assert (r["alphaPanelFewestCoins"], r["alphaPanelMostCoins"]) == (24, 30)

    text = result["text"]
    assert line(text, "All coins")[4:] == [
        f"{yearly(top):+.1f}%", f"{spread:+.1f}%", "19", "2021-01-02",
    ]  # fmt: skip
    assert line(text, "Still trade")[4] == f"{lived:+.1f}%"
    assert line(text, "Total loss")[4] == f"{yearly(worst):+.1f}%"
    assert f"Less all coins: top third {lived - yearly(top):+.1f} points" in text


def test_a_merged_coin_is_no_total_loss() -> None:
    r = read(coins_panel(leaving(["C00"], 50.0), merged=("C00",)))["readings"]
    assert r["alphaPanelTopMeanPct"] == pytest.approx(-5.0 / PERIODS)
    for key in ("TopMeanPct", "TopReturnPerYearPct", "TopMinusAllPerYearPct", "IcMean", "Periods"):
        assert r[f"alphaPanelTotalLoss{key}"] == r[f"alphaPanel{key}"], key


def test_the_text_says_what_holds_for_these_coins() -> None:
    result = read(coins_panel(leaving(GONE, 1.0)))
    text, notes = result["text"], result["readings"]["alphaNotes"]
    for sentence in (
        "30 coins, 6 of them left Binance.",
        "Only pairs that began on Binance by August 2020; coins born later are missing.",
        "Every coin pays the same commission here; small coins cost more in life.",
        "A day without a bar stays empty.",
        "A period of all coins holds 24 to 30 coins.",
        "Harsher than life: some of these coins still trade on other exchanges.",
    ):
        assert text.count(sentence) == 1, sentence
        assert notes.count(sentence) == 1, sentence
    assert "2021-01-01 to 2021-04-10" in text
    assert "The history is from 2021-01-01 to 2021-04-10." in notes
    for words in ("survivors only", "ALPHA's lists", "120", "hindsight"):
        assert words not in text
        assert words not in notes
    for name in ("Least traded", "Middle traded", "Most traded"):
        assert line(text, name) == ["too", "few", "coins"]
    json.dumps(result, allow_nan=False)


def walks(coins: int = 66, days: int = 200) -> pd.DataFrame:
    z = np.random.default_rng(5).standard_normal((days, coins))
    close = flat(coins, days)
    return close * np.exp(np.cumsum(0.02 * z, axis=0))


def momentum(p: WidePanel) -> pd.DataFrame:
    return p.close.pct_change(20)


def test_one_row_with_four_tries() -> None:
    close = walks()
    close.iloc[150:, :3] = np.nan
    result = read(coins_panel(close), momentum)
    (row,) = read_rows()
    assert (row["market"], row["variants"]) == ("PANEL:crypto-wide|1d", 4)
    assert len(row["variant_sharpes"]) == 4
    assert len(set(row["variant_sharpes"])) == 4
    assert result["readings"]["alphaTrialCount"] == 4
    assert "Counted as 4 tries at PANEL:crypto-wide|1d" in result["text"]
    assert result["runId"] == row["run_index"]
    assert result["text"].count("that it beats the best of 4 tries without skill, ") == 1
    assert len(result["text"]) < 3000


def test_thirds_that_hold_too_few_coins_are_tries_without_a_sharpe() -> None:
    read(coins_panel(leaving(GONE, 1.0)))
    (row,) = read_rows()
    assert (row["variants"], len(row["variant_sharpes"])) == (4, 1)


def test_each_third_by_traded_value_is_read_alone() -> None:
    close = flat(66)
    # The coins with the most traded value rise by 1% a day; the factor does not know it.
    volume = close * 0 + np.arange(1, 67)
    rise = 1.01 ** np.arange(DAYS)
    close.iloc[:, 44:] = close.iloc[:, 44:].mul(rise, axis=0)
    panel = coins_panel(close)
    object.__setattr__(panel, "volume", volume)

    result = read(panel)
    r = result["readings"]

    week = (1.01**5 - 1) * 100
    assert [r[f"alphaPanel{n}TopMeanPct"] for n in ("Least", "Middle", "Most")] == pytest.approx(
        [0.0, 0.0, week]
    )
    # Twenty days of traded value are there on row 19, so the first rebalance day is row 20.
    assert r["alphaPanelMostFirstDay"] == "2021-01-22"
    assert line(result["text"], "Most traded")[-1] == "2021-01-22"


def test_a_factor_that_reads_tomorrow_is_flagged() -> None:
    panel = coins_panel(walks())
    clean = read(panel, momentum)
    leaky = read(panel, lambda p: p.close.pct_change().shift(-1))
    assert "Look-ahead suspected" not in clean["text"]
    assert "Look-ahead suspected" in leaky["text"]
    assert len(leaky["text"]) < 3000
    assert [row["labels"] for row in read_rows()] == [[], ["lookahead-suspected"]]


@pytest.mark.parametrize("name", crypto_wide.TRADES)
def test_a_factor_that_reads_later_trades_is_flagged(name: str) -> None:
    panel = coins_panel(walks())
    traded = pd.DataFrame(
        np.random.default_rng(3).random(panel.close.shape),
        index=panel.close.index,
        columns=panel.close.columns,
    )
    object.__setattr__(panel, name, traded)
    clean = read(panel, lambda p: getattr(p, name))
    leaky = read(panel, lambda p: getattr(p, name).shift(-5))
    assert "Look-ahead suspected" not in clean["text"]
    assert "Look-ahead suspected" in leaky["text"]
    assert [row["labels"] for row in read_rows()] == [[], ["lookahead-suspected"]]


def test_later_bars_change_no_earlier_period_and_no_earlier_third() -> None:
    close = walks()
    close.iloc[90:, 0] = np.nan
    first = coins_panel(close)
    moved = close.copy()
    moved.iloc[121:] *= np.linspace(0.1, 9, 66)
    later = coins_panel(moved)
    object.__setattr__(later, "volume", later.volume * 1.0)
    later.volume.iloc[121:] *= np.linspace(500, 1, 66)

    def seen(p: WidePanel) -> list[pd.DataFrame]:
        values = momentum(p)
        fwd = panel_stats.forward_returns(p.open, 5, p.close)
        rows = panel_stats.rebalance_rows(values, 5)
        thirds = panel_coins.traded_value_thirds(values, p)
        held = [values, *thirds.values()]
        made = [panel_stats.period_table(v, fwd, rows)[0] for v in held]
        made.append(
            panel_stats.period_table(values, panel_coins.with_total_loss(fwd, p, 5), rows)[0]
        )
        # Row 114 is sold at the open of row 120, the last one before the change.
        return [m[m.index <= p.close.index[115]] for m in made] + [
            t.iloc[:121] for t in thirds.values()
        ]

    before, after = seen(first), seen(later)
    assert all(len(part) > 5 for part in before)
    for one, other in zip(before, after, strict=True):
        pd.testing.assert_frame_equal(one, other)
    last = [
        panel_coins.traded_value_thirds(momentum(p), p)["Least"].iloc[-1] for p in (first, later)
    ]
    assert not last[0].notna().equals(last[1].notna())


def test_without_a_panel_the_files_are_read(monkeypatch: pytest.MonkeyPatch) -> None:
    panel = coins_panel(leaving(GONE, 1.0))
    monkeypatch.setattr(panel_coins, "wide_panel", lambda: panel)
    found = panel_test(fixed(panel), name="made up", asset_class="crypto-wide")
    assert "30 crypto-wide markets" in found["text"]
    assert "past winners" not in found["text"]


def test_a_panel_without_its_coins_is_one_sentence() -> None:
    bare = coins_panel(flat())
    plain = crypto_wide.ResearchPanel(
        **{k: getattr(bare, k) for k in crypto_wide.ResearchPanel.__dataclass_fields__}
    )
    with pytest.raises(PanelTestError, match="leave `panel` out"):
        read(plain)
    assert read_rows() == []


# Printed by the code before the coins that left could be ranked. The line on luck, the sentence on
# today's list and the return a year before costs came later.
STOCK_TEXT = (
    "Panel test: made up. 30 stock markets, 100 UTC days (2021-01-01 to 2021-04-10). Stock "
    "lists hold survivors only: delisted names are absent. Prices leave dividends out. "
    "The markets are today's list. This flatters a rule that buys past winners, because many names "
    "are on the list because they rose.\n"
    "Rule: rank by the factor at the close of day t; buy at the next open; sell at the open "
    "5 days later. Every 5 bars, so periods do not overlap. Commission 0.10% a side.\n"
    "Rank correlation of factor with the next return: mean 0.000, spread 0.000, above 0 on "
    "0% of 0 days.\n"
    "Return per period before costs: top third +0.00%, middle third +0.00%, bottom third "
    "+0.00%, all markets +0.00%.\n"
    "Top third replaces 3% of its names each period. After costs: top third -1.1% a year "
    "(+0.0% before costs); top third minus all markets -1.1% a year; the same "
    "markets held equally +0.0% a year, without costs.\n"
    "Luck: the chance that the top third less all markets is above 0 is under 1%.\n"
    "Earlier part (2021-01-02 to 2021-03-03): rank correlation 0.000, top third -1.8% a "
    "year, top minus all -1.8% a year (12 periods). Recent part (2021-03-03 to 2021-04-10): "
    "rank correlation 0.000, top third +0.0% a year, top minus all +0.0% a year (7 periods).\n"
    "The rank correlation is not defined on any day because the factor does not vary across "
    "markets.\n"
    "Only 19 periods: its numbers say little.\n"
    "6 of 30 markets have a one-day move over 50% up or 30% down: C00 (-99% on 2021-03-02), "
    "C01 (-99% on 2021-03-02), C02 (-99% on 2021-03-02), C03 (-99% on 2021-03-02), "
    "C04 (-99% on 2021-03-02) and 1 more.\n"
    "A panel reading: no order fills were simulated. Counted as one try at PANEL:stock|1d "
    "(run 1; 1 tries so far)."
)


def test_a_stock_panel_reads_as_before() -> None:
    panel = coins_panel(leaving(GONE, 1.0))
    result = panel_test(fixed(panel), name="made up", panel=panel)
    assert result["text"] == STOCK_TEXT
    assert read_rows()[0]["variants"] == 1


def test_the_wide_list_counts_the_coins_with_a_jump_and_names_none() -> None:
    result = read(coins_panel(leaving(GONE, 1.0)))
    [said] = [line for line in result["text"].splitlines() if "one-day move" in line]
    assert said == "6 of 30 markets have a one-day move over 50% up or 30% down."
    assert [fault["symbol"] for fault in result["faults"]["jump"]] == GONE


def test_without_closes_the_returns_are_as_before() -> None:
    opens = pd.DataFrame(np.random.default_rng(1).random((300, 40)) * 100)
    opens = opens.where(opens > 9)
    before = opens.shift(-6) / opens.shift(-1) - 1
    pd.testing.assert_frame_equal(panel_stats.forward_returns(opens, 5), before, check_exact=True)
