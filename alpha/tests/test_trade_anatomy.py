"""The worst and best point of each trade, on ten bars where each figure is worked out by hand.

The bars of `f10`: bar i opens at 100 + i, its low and high lie 2 either side, it closes 1 above.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
from alpha_terminal.anatomy import excursions, kept_to, trade_anatomy, worst_first
from alpha_terminal.engine.ledger import append_row, read_rows
from alpha_terminal.engine.recorded import SURVIVORS, RecordedError, load_run
from alpha_terminal.engine.run_series import (
    equity_by_bar,
    exposure_by_bar,
    market_by_bar,
    side_by_bar,
)
from alpha_terminal.engine.run_store import store_result
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.reports.words import FORBIDDEN_WORDS


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    return tmp_path / "state"


def test_a_long_trade_with_a_stop(f10) -> None:
    # In at 102, out at 105; bars 2 to 4 reach from 100 to 106; the stop risks 3.
    AlphaEngine().run('trades = [{"entry_i": 2, "exit_i": 5, "stop": 99}]', f10(), "T", "1d")
    run = load_run(1)
    (trade,) = excursions(run.result["trades"], run.bars)
    assert trade.worst == pytest.approx(-2 / 102)
    assert trade.best == pytest.approx(4 / 102)
    assert trade.risk == pytest.approx(3 / 102)
    # 3 gained less 0.1% of 102 and of 105, over the 3 risked.
    assert trade.result_r == pytest.approx((3 - 0.207) / 3)


def test_a_short_trade_reads_the_other_way(f10) -> None:
    script = 'trades = [{"entry_i": 2, "exit_i": 5, "dir": "short", "stop": 106}]'
    AlphaEngine().run(script, f10(), "T", "1d")
    run = load_run(1)
    (trade,) = excursions(run.result["trades"], run.bars)
    assert trade.worst == pytest.approx(-4 / 102)
    assert trade.best == pytest.approx(2 / 102)
    assert trade.result_r == pytest.approx((-3 - 0.207) / 4)


def test_part_of_a_bar_is_not_counted(f10) -> None:
    # A same-bar trade shows its two prices only. An entry above the open leaves out that bar's
    # high and low, because they may have come first; its close came after.
    script = (
        'trades = [{"entry_i": 2, "exit_i": 2, "exit": 103},'
        ' {"entry_i": 4, "exit_i": 6, "entry": 103}]'
    )
    AlphaEngine().run(script, f10(), "T", "1d")
    run = load_run(1)
    same_bar, later = excursions(run.result["trades"], run.bars)
    assert (same_bar.worst, same_bar.best) == (0.0, pytest.approx(1 / 102))
    assert (later.worst, later.best) == (0.0, pytest.approx(4 / 103))


def test_each_stop_stays_with_its_own_trade(f10) -> None:
    late, early = '"entry_i": 6, "exit_i": 8, "stop": 200', '"entry_i": 2, "exit_i": 5, "stop": 99'
    script = "trades = [{" + late + "}, {" + early + "}]"
    result = AlphaEngine().run(script, f10(), "T", "1d")
    assert [t["stop"] for t in load_run(1).result["trades"]] == [99.0, None]
    assert "1 planned stop(s) are not a price on the losing side" in result.stats["alphaNotes"]
    # A stop at the entry risks nothing, so no R can be made from it.
    at_entry = 'trades = [{"entry_i": 2, "exit_i": 5, "stop": 102}]'
    AlphaEngine().run(at_entry, f10(), "T", "1d")
    assert load_run(2).result["trades"][0]["stop"] is None


def test_the_side_held(f10) -> None:
    script = (
        'trades = [{"entry_i": 2, "exit_i": 5}, {"entry_i": 6, "exit_i": 8, "dir": "short"},'
        ' {"entry_i": 9, "exit_i": 9}]'
    )
    AlphaEngine().run(script, f10(), "T", "1d")
    assert side_by_bar(load_run(1)).tolist() == [0, 0, 1, 1, 1, 0, -1, -1, 0, 0]


def test_a_stop_changes_no_figure(f10) -> None:
    plain = AlphaEngine().run('trades = [{"entry_i": 2, "exit_i": 5}]', f10(), "T", "1d")
    with_stop = AlphaEngine().run(
        'trades = [{"entry_i": 2, "exit_i": 5, "stop": 99}]', f10(), "T", "1d"
    )
    assert with_stop.equity_curve == plain.equity_curve
    assert with_stop.stats["sharpeRatio"] == plain.stats["sharpeRatio"]


def test_later_bars_change_no_earlier_trade(f10) -> None:
    script = 'trades = [{"entry_i": 2, "exit_i": 5}]'
    AlphaEngine().run(script, f10(), "T", "1d")
    AlphaEngine().run(script, f10(bar5={"high": 500.0}, bar7={"low": 1.0}), "T", "1d")
    first, second = (excursions(r.result["trades"], r.bars) for r in map(load_run, (1, 2)))
    assert first == second


def test_the_text_names_the_largest_loss_and_adds_no_try(walk400) -> None:
    script = 'trades = [{"entry_i": i, "exit_i": i + 5} for i in range(20, 390, 7)]'
    AlphaEngine().run(script, walk400, "T", "1d")
    run = load_run(1)
    assert equity_by_bar(run).iloc[-1] == pytest.approx(100_000 + run.row["readings"]["netProfit"])
    found = excursions(run.result["trades"], run.bars)
    text = str(trade_anatomy(1))
    deepest = found[int(worst_first(found)[0])]
    assert f"{deepest.pnl_pct:+.1f}%" in text.split("Worst results first:")[1].split("\n")[2]
    assert "53 trades" in text
    assert "Trades without a stop on record, so without R: 53." in text
    assert len(text) < 3000
    first, look = read_rows()
    assert (look["kind"], look["look"], look["variants"]) == ("look", "trade_anatomy", 0)
    assert first["variants"] == 1


def test_a_run_that_cannot_be_read_is_a_sentence(f10, state: Path) -> None:
    assert "No run is recorded yet" in str(trade_anatomy(1))
    AlphaEngine().run("trades = []", f10(), "T", "1d")
    assert str(trade_anatomy(1)) == "Run 1 made no trades."
    assert str(trade_anatomy(7)) == "There is no run 7. The newest run is 1."
    append_row({"source": "setup_lab", "kind": "setup_lab", "labels": []})
    assert "is not a backtest" in str(trade_anatomy(2))
    old = {"entry_ts": 1577836800, "exit_ts": 1577923200, "direction": "long", "pnl": 1.0}
    result = {"ts": [], "returns": [], "trades": [old], "capital": 1.0}
    append_row({**read_rows()[0], "result_sha256": store_result(result)})
    assert str(trade_anatomy(3)) == (
        "Run 3 was recorded before trade prices were kept. Run the test again."
    )
    assert len(read_rows()) == 3
    (copy,) = (state / "data").iterdir()
    copy.write_bytes(b"damaged")
    with pytest.raises(RecordedError, match="Run the test again"):
        load_run(1)


def test_the_market_line(f10) -> None:
    AlphaEngine().run('trades = [{"entry_i": 2, "exit_i": 5}]', f10(), "T", "1d")
    moves = market_by_bar(load_run(1))
    assert len(moves) == 9
    assert moves.iloc[0] == pytest.approx(102 / 101 - 1)


def test_the_account_line_ends_at_the_stored_profit(f10) -> None:
    # The trade earns on the first bar too; the stored returns start one bar later.
    script = 'trades = [{"entry_i": 0, "exit_i": 9, "qty": 100}]'
    AlphaEngine().run(script, f10(), "T", "1d", {"commission_pct": 0})
    run = load_run(1)
    line = equity_by_bar(run)
    assert line.iloc[0] == pytest.approx(100_000 + 100)
    assert line.iloc[-1] == pytest.approx(100_000 + 900)
    held = exposure_by_bar(run)
    assert held.iloc[2] == pytest.approx(100 * 103 / (100_000 + 300))
    assert held.iloc[9] == 0


def test_the_value_held_is_below_zero_for_a_short_and_unknown_without_an_account(f10) -> None:
    short = 'trades = [{"entry_i": 0, "exit_i": 9, "qty": 100, "dir": "short"}]'
    AlphaEngine().run(short, f10(), "T", "1d", {"commission_pct": 0})
    assert exposure_by_bar(load_run(1)).iloc[2] == pytest.approx(-100 * 103 / (100_000 - 300))
    # The script drops bars 0, 1 and 5. The account of bar 5 is the one of bar 4.
    drops = "df.drop(index=[0, 1, 5], inplace=True)\ndf.reset_index(drop=True, inplace=True)\n"
    script = drops + 'trades = [{"entry_i": 0, "exit_i": 6, "qty": 100}]'
    AlphaEngine().run(script, f10(), "T", "1d", {"commission_pct": 0})
    held = exposure_by_bar(load_run(2))
    assert np.isnan(held.iloc[:2]).all()
    assert held.iloc[5] == pytest.approx(100 * 106 / (100_000 + 300))
    # 10,000 shares short from 100: the account of 100,000 is gone when the price is 110.
    gone = f10(**{f"bar{i}": {"high": 120.0, "close": 111.0} for i in (6, 7)})
    AlphaEngine().run(short.replace("100,", "10_000,"), gone, "T", "1d", {"commission_pct": 0})
    held = exposure_by_bar(load_run(3))
    assert (held.iloc[:6] < 0).all()
    assert np.isnan(held.iloc[6:]).all()


def test_a_run_stored_without_sizes_has_no_exposure_but_keeps_its_side(f10) -> None:
    AlphaEngine().run('trades = [{"entry_i": 2, "exit_i": 5}]', f10(), "T", "1d")
    result = load_run(1).result
    old = {k: v for k, v in result["trades"][0].items() if k != "qty"}
    row = {**read_rows()[0], "result_sha256": store_result({**result, "trades": [old]})}
    append_row(row)
    assert side_by_bar(load_run(2)).sum() == 3
    with pytest.raises(RecordedError, match="before trade sizes were kept"):
        exposure_by_bar(load_run(2))


def test_the_text_states_the_cost_and_grades_nothing(walk400) -> None:
    script = (
        'trades = [{"entry_i": i, "exit_i": i + 5, "stop": df.open[i] * 0.98}'
        " for i in range(20, 390, 7)]"
    )
    AlphaEngine().run(script, walk400, "T", "1d")
    text = str(trade_anatomy(1))
    assert "commission 0.10% a side" in text and SURVIVORS in text
    assert "it adds no try, because it chooses nothing" in text
    assert re.search(r"[+-]\d\.\d\dR", text) and "without R" not in text
    assert len(text) < 3000
    assert not set(re.findall(r"[a-z]+", text.lower())) & {*FORBIDDEN_WORDS, "good", "bad"}


def test_the_rows_hold_the_right_trades(f10) -> None:
    # Bar i opens at 100 + i. Longs gain and shorts lose, so three gained and six lost.
    side = ["long", "short", "short", "long", "short", "short", "long", "short", "short"]
    script = f"side = {side}\n" + (
        'trades = [{"entry_i": i, "exit_i": i + 1, "dir": side[i]} for i in range(9)]'
    )
    AlphaEngine().run(script, f10(), "T", "1d", {"commission_pct": 0})
    text = str(trade_anatomy(1))
    assert re.search(r"^gained: worst point +3 +-1\.9%", text, re.M)
    assert re.search(r"^lost: worst point +6 +-1\.9%", text, re.M)
    worst, best = text.split("Worst results first:\n")[1].split("Best results:\n")
    assert re.findall(r"short|long", worst) == ["short"] * 5
    rows = best.split("\n")[1:5]
    assert [re.search(r"long|short", row) is not None for row in rows] == [True] * 3 + [False]
    # The first long gained 1 of 100, the next 1 of 103 and the last 1 of 106.
    assert [row.split()[0] for row in rows[:3]] == ["2020-01-01", "2020-01-04", "2020-01-07"]


def test_one_trade_is_not_called_trades(f10) -> None:
    AlphaEngine().run('trades = [{"entry_i": 2, "exit_i": 5}]', f10(), "T", "1d")
    assert "\n1 trade. Worst and best point" in str(trade_anatomy(1))


def test_a_script_that_drops_bars_can_be_read(walk400) -> None:
    script = (
        'df["m"] = df["close"].rolling(50).mean()\ndf.dropna(inplace=True)\n'
        'trades = [{"entry_i": i, "exit_i": i + 5} for i in range(0, 300, 7)]'
    )
    AlphaEngine().run(script, walk400, "T", "1d")
    run = load_run(1)
    line = equity_by_bar(run)
    assert line.index[0] == walk400["ts"].iloc[49]
    assert line.iloc[-1] == pytest.approx(100_000 + run.row["readings"]["netProfit"])
    assert "43 trades" in str(trade_anatomy(1))


def test_equal_results_are_shown_once(f10) -> None:
    # Six trades with one result: five rows stand under the worst, so one is left for the best.
    script = 'trades = [{"entry_i": i, "exit_i": i, "exit": 100 + i} for i in range(6)]'
    AlphaEngine().run(script, f10(), "T", "1d", {"commission_pct": 0})
    worst, best = str(trade_anatomy(1)).split("Worst results first:\n")[1].split("Best results:\n")
    days = re.findall(r"^2020-01-\d\d", worst + best, re.M)
    assert sorted(days) == [f"2020-01-0{n}" for n in range(1, 7)]


def test_a_stop_that_is_no_price_is_left_out(f10) -> None:
    script = 'trades = [{"entry_i": 2, "exit_i": 5, "stop": s} for s in ("x", 10**400, -5)]'
    result = AlphaEngine().run(script, f10(), "T", "1d")
    assert [t["stop"] for t in load_run(1).result["trades"]] == [None] * 3
    assert "3 planned stop(s)" in result.stats["alphaNotes"]


def test_a_damaged_copy_or_a_walk_forward_is_a_sentence_and_no_row(f10, walk400, state) -> None:
    AlphaEngine().run('trades = [{"entry_i": 2, "exit_i": 5}]', f10(), "T", "1d")
    (copy,) = (state / "data").iterdir()
    copy.write_bytes(b"damaged")
    assert "stored bars of run 1 are missing or damaged" in str(trade_anatomy(1))
    script = 'trades = [{"entry_i": i, "exit_i": i + params["n"]} for i in range(0, 380, 9)]'
    AlphaEngine().walkforward(script, walk400, {"n": "3,5"}, folds=2)
    assert "This run tried many settings" in str(trade_anatomy(2))
    assert len(read_rows()) == 2


@pytest.mark.parametrize("share", [0.75, 0.9])
def test_the_share_inside_a_level_is_never_below_its_name(share: float) -> None:
    rng = np.random.default_rng(3)
    for count in range(1, 61):
        points = rng.normal(size=count)
        level = kept_to(points, share)
        assert level in points
        assert np.mean(points <= level) >= share
        # It is the nearest such trade: one trade closer in, and too few are inside.
        assert np.mean(points < level) < share


def test_the_table_shows_the_levels_of_real_trades(f10) -> None:
    lows = {f"bar{i}": {"low": low} for i, low in enumerate((99, 98, 97, 94.2))}
    prices = {"open": 100.0, "high": 104.0, "close": 100.0}
    frame = f10(**{bar: {**prices, **low} for bar, low in lows.items()}, bar4={"open": 100.0})
    script = 'trades = [{"entry_i": i, "exit_i": i + 1, "exit": 101} for i in range(4)]'
    AlphaEngine().run(script, frame, "T", "1d", {"commission_pct": 0})
    assert re.search(
        r"^gained: worst point +4 +-2\.5% +-3\.0% +-5\.8%$", str(trade_anatomy(1)), re.M
    )


def sized(f10, sizes: tuple[int, int], **later: dict) -> str:
    """Bar i opens at 100 + i: a short from 101 to 103 and one from 105 to 106."""
    spans = [
        {"entry_i": i, "exit_i": o, "dir": "short", "qty": qty}
        for (i, o), qty in zip(((1, 3), (5, 6)), sizes, strict=True)
    ]
    options = {"commission_pct": 0, "capital": 10_000}
    AlphaEngine().run(f"trades = {spans}", f10(**later), "T", "1d", options)
    return str(trade_anatomy(len(read_rows())))


def test_the_trade_that_cost_the_account_most_is_named_when_it_is_another(f10) -> None:
    # 2 lost on 1 share is -1.98% of the trade; 90 lost of the 9,998 left is 0.90%.
    text = sized(f10, (1, 90))
    named = "Cost the account most: -0.9% of the account, 2020-01-06 to 2020-01-07."
    worst = text.split("Worst results first:\n")[1]
    assert worst.split("\n")[3] == named
    # The bars after it change nothing.
    assert named in sized(f10, (1, 90), bar8={"high": 500.0, "close": 400.0}, bar9={"open": 300.0})
    assert "the account most" not in sized(f10, (90, 1))


def test_a_small_cost_is_not_shown_as_nothing(f10) -> None:
    # 3 lost of 9,998 is 0.030%.
    assert "Cost the account most: -0.030% of the account" in sized(f10, (1, 3))
