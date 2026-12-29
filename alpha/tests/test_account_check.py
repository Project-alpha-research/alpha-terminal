"""The second opinion on a small account: what the lab is asked, and what is said of its answer.

The first part plays the lab, so a check without it still catches a break. The last part needs the
lab with vectorbt (`uv sync --frozen --project alpha/workers/lab`) and books made-up trades there.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal import account_check
from alpha_terminal.account_check import check_account
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.lab import LabError, lab_python

DAY = 86400
SITES = "lib/python3.12/site-packages/vectorbt"
real_lab = pytest.mark.skipif(
    not (lab_python().parents[1] / SITES).is_dir(), reason="the lab has no vectorbt here"
)


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))


def bars_at(price: np.ndarray) -> pd.DataFrame:
    ts = 1577836800 + np.arange(len(price)) * DAY
    frame = {"ts": ts, "open": price, "high": price + 1, "low": price - 1, "close": price}
    return pd.DataFrame(frame | {"volume": 1000.0})


STEP = bars_at(np.repeat([300.0, 330.0], 5))


def backtest(bars: pd.DataFrame, trades: list[dict], pct: float = 0, symbol: str = "TEST") -> int:
    AlphaEngine().run(f"trades = {trades!r}", bars, symbol, "1d", {"commission_pct": pct})
    return len(read_rows())


def play(monkeypatch: pytest.MonkeyPatch, **answer) -> list[tuple]:
    asked = []

    def lab(program: str, payload: dict, seconds: float) -> dict:
        asked.append((program, payload))
        return answer

    monkeypatch.setattr(account_check, "run_lab", lab)
    return asked


def test_one_trade_by_hand_and_the_same_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    # 5,000 buys 16 shares at 300. They gain 480, and two orders cost the smallest fee of 1 each.
    asked = play(monkeypatch, final=5478.0, fees=2.0, trades=[0], shares=[16.0])
    run = backtest(STEP, [{"entry_i": 2, "exit_i": 7}])
    text = str(check_account(run, 5000, fee_per_share=0.005, min_fee=1.0))
    ((program, payload),) = asked
    assert program == "small_account_check"
    assert payload == {
        "entry": [300.0], "exit": [330.0], "side": [1], "share": [1.0], "account": 5000.0,
        "pct": 0.0, "per_share": 0.005, "min_fee": 1.0, "whole": True,
    }  # fmt: skip
    assert text.count("5,478.00") == 2
    assert "the same shares in every trade and the same final amount" in text
    row = read_rows()[-1]
    assert (row["kind"], row["look"], row["variants"]) == ("look", "account_check", 0)


def test_a_short_trade_of_a_coin_is_sent_as_one(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = play(monkeypatch, final=5000.0, fees=0.0, trades=[], shares=[])
    trade = {"entry_i": 2, "exit_i": 7, "side": "short"}
    check_account(backtest(STEP, [trade], 0.1, "BTC/USD"), 5000)
    sent = asked[0][1]
    assert (sent["side"], sent["whole"], sent["pct"], sent["per_share"]) == ([-1], False, 0.1, None)


@pytest.mark.parametrize(
    ("answer", "said"),
    [
        ({"final": 5448.0, "shares": [15.0]}, "part at filled trade 1: ALPHA holds 16 shares, vec"),
        ({"final": 5000.0, "shares": []}, "ALPHA fills 1 trades and vectorbt 0."),
        ({"final": 5470.5, "shares": [16.0]}, "the final amounts are 7.50 apart"),
    ],
)
def test_a_difference_is_named(monkeypatch: pytest.MonkeyPatch, answer: dict, said: str) -> None:
    play(monkeypatch, fees=2.0, trades=[], **answer)
    run = backtest(STEP, [{"entry_i": 2, "exit_i": 7}])
    assert said in str(check_account(run, 5000, min_fee=1.0))


def test_trades_that_overlap_are_not_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = play(monkeypatch)
    run = backtest(STEP, [{"entry_i": 1, "exit_i": 6, "qty": 9}, {"entry_i": 3, "exit_i": 8}])
    assert "overlap" in str(check_account(run, 5000))
    assert not asked


def test_a_wrong_value_no_run_and_no_lab_are_sentences(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_lab(*_args) -> dict:
        raise LabError("The lab is not installed on this computer.")

    monkeypatch.setattr(account_check, "run_lab", no_lab)
    assert "above 0" in str(check_account(1, -5))
    assert "above 0" in str(check_account(1, None))
    assert "min_fee must be" in str(check_account(1, 5000, min_fee=-1))
    run = backtest(STEP, [{"entry_i": 2, "exit_i": 7}])
    assert str(check_account(run, 5000)) == "The lab is not installed on this computer."
    assert "no trades" in str(check_account(backtest(STEP, []), 5000))


@real_lab
@pytest.mark.parametrize("seed", range(6))
def test_vectorbt_gives_the_same_shares_fees_and_cash(seed: int) -> None:
    rng = np.random.default_rng(seed)
    price = np.exp(np.cumsum(rng.normal(0, 0.02, 400))) * (8, 60, 400)[seed % 3]
    at = np.sort(rng.choice(np.arange(2, 398), 50, replace=False)).tolist()
    trades = [{"entry_i": a, "exit_i": b} for a, b in zip(at[::2], at[1::2], strict=True)]
    for trade in trades[:: seed % 2 + 2]:
        trade |= {"side": "short"} if seed > 2 else {"qty": float(4e4 / price[trade["entry_i"]])}
    run = backtest(bars_at(price), trades, (0, 0.05, 0.5)[seed % 3], ("TEST", "BTC/USD")[seed == 5])
    more = {"fee_per_share": 0.005} if seed == 1 else {}
    found = check_account(run, (500, 5000)[seed % 2], min_fee=(1.0, 5.0)[seed % 2], **more)
    ours, theirs = found.data["ours"], found.data["theirs"]
    assert theirs["final"] == pytest.approx(ours["final"], abs=1e-6)
    assert theirs["fees"] == pytest.approx(ours["fees"], abs=1e-6)
    assert theirs["shares"] == pytest.approx([made["shares"] for made in ours["made"]], abs=1e-9)
    assert "to the cent" in str(found)


@real_lab
def test_a_percent_fee_that_only_just_reaches_the_smallest_fee() -> None:
    """0.5% of 1,000 is 5, but beside the fee only 995 can be bought: the smallest fee counts."""
    run = backtest(STEP, [{"entry_i": 2, "exit_i": 7}], 0.5, "BTC/USD")
    found = check_account(run, 1000, min_fee=5.0)
    assert found.data["theirs"]["shares"] == pytest.approx([995 / 300])
    # Bought for 995 and a fee of 5, sold for 1,094.50 and a fee of 0.5% of that.
    assert found.data["theirs"]["final"] == pytest.approx(1094.5 - 5.4725)
    assert "to the cent" in str(found)


@real_lab
def test_the_check_would_see_a_wrong_booking(monkeypatch: pytest.MonkeyPatch) -> None:
    """Our booking with a smallest fee that it forgets: vectorbt says so."""
    real = account_check.small_account

    def forgets(*args, terms, **more) -> dict:
        return real(*args, terms=account_check.Terms(terms.account), **more)

    monkeypatch.setattr(account_check, "small_account", forgets)
    run = backtest(STEP, [{"entry_i": 2, "exit_i": 7}])
    assert "final amounts are 10.00 apart" in str(check_account(run, 5000, min_fee=5.0))
