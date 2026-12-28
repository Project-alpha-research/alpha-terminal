"""When the trades of a recorded run won and when they lost, by the state of the bar before entry.

The runs are real ones through the app or our engine, on bars made up here. The planted market
gains only after a deep fall; the random results have no pattern, so what they show is luck.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.trials import earlier_looks
from alpha_terminal.launcher import build_app
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.setup_lab import when_trades
from alpha_terminal.setup_lab.states import QUESTIONS
from alpha_terminal.setup_lab.when_trades import entry_states, recent_entries, trade_rows
from fastapi.testclient import TestClient

DAY = 86400
START = 1420070400  # Thursday 2015-01-01
FALL = "fall from the 60-bar high"
KNOWN = "This describes trades that are already known. A rule made from it is a new idea and needs"
SLICE_LINE = re.compile(
    r"^(?!all trades).+ \| \d+ \d+ \d+ \d+ \| [+-]\d+\.\d\d (none|[+-]\d+\.\d\d) \| "
    r"(none|[+-]\d+\.\d\d) \d+, (none|[+-]\d+\.\d\d) \d+ \| \d\.\d{4} \d\.\d{3}$"
)

pytestmark = pytest.mark.usefixtures("state")


def frame(opened: np.ndarray, close: np.ndarray, step: int = DAY) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ts": START + np.arange(len(close)) * step,
            "open": opened,
            "high": np.maximum(opened, close),
            "low": np.minimum(opened, close),
            "close": close,
            "volume": 1e3,
        }
    )


def full_walk(seed: int, count: int, step: int = DAY) -> pd.DataFrame:
    """A walk with gaps, wicks and volume, so every question has every answer."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, count)))
    opened = np.r_[100.0, close[:-1]] * np.exp(rng.normal(0, 0.006, count))
    df = frame(opened, close, step)
    df["high"] *= np.exp(rng.exponential(0.01, count))
    df["low"] *= np.exp(-rng.exponential(0.01, count))
    df["volume"] = rng.lognormal(10, 1, count)
    return df


def planted() -> pd.DataFrame:
    """Six rounds of 100 bars: 80 slowly falling, ten that fall 2% each, ten that make it good."""
    moves = np.r_[np.full(80, -0.0005), np.full(10, -0.02), np.full(10, 0.024)]
    close = 100 * np.exp(np.cumsum(np.tile(moves, 6)))
    return frame(np.r_[100.0, close[:-1]], close)


# In each round one trade on the bar after the deep fall, and two in the slow part that lose.
PLANTED = """trades = []
for k in range(0, 600, 100):
    trades += [{"entry_i": k + i, "exit_i": k + i + 5} for i in (65, 72, 90)]
"""


def engine_run(df: pd.DataFrame, script: str, timeframe: str = "1d", **options: object) -> int:
    AlphaEngine().run(script, df, "TEST", timeframe, {"commission_pct": 0.1, **options})
    return len(read_rows())


def every(step: int, side: str = '"long"') -> str:
    return (
        f'trades = [{{"entry_i": i, "exit_i": i + 3, "direction": {side}}} '
        f"for i in range(210, len(df) - 3, {step})]"
    )


def slice_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if SLICE_LINE.match(line)]


def by_slice(reading) -> dict[tuple[str, str], dict]:
    return {(row["question"], row["label"]): row for row in reading.data["slices"]}


@pytest.fixture
def post() -> Callable[..., int]:
    """Makes one backtest of the planted market through the app; the answer is its run number."""

    class Bars:
        name = "lse"

        def configured(self) -> bool:
            return True

        def candles(self, symbol: str, timeframe: str, **kwargs: object) -> pd.DataFrame:
            return planted()

    app = build_app()
    app.state.registry.register(Bars())
    client = TestClient(app, base_url="http://127.0.0.1")

    def send(script: str) -> int:
        body = {
            "engine": "python",
            "provider": "lse",
            "symbol": "TEST",
            "timeframe": "1d",
            "script": script,
            "limit": 0,
            "options": {"commission_pct": 0.2},
        }
        answer = client.post("/api/backtest", json=body)
        assert answer.status_code == 200, answer.text
        return answer.json()["stats"]["alphaRunId"]

    return send


def test_a_market_that_gains_only_after_a_deep_fall(post: Callable[..., int]) -> None:
    run = post(PLANTED)
    result = when_trades(run)
    rows = by_slice(result)
    deep, shallow = rows[FALL, "over 15%"], rows[FALL, "under 5%"]
    assert (deep["n"], deep["winners"], deep["losers"], deep["share"]) == (6, 6, 0, 1.0)
    assert (shallow["n"], shallow["winners"], shallow["losers"], shallow["share"]) == (12, 0, 12, 0)
    # Five moves of 2.4% or of -0.05%, less 0.2% of the money at the entry and at the exit.
    up, down = np.exp(0.12), np.exp(-0.0025)
    gain, loss = up - 1 - 0.002 * (1 + up), down - 1 - 0.002 * (1 + down)
    assert deep["mean"] == shallow["others"] == pytest.approx(gain)
    assert shallow["mean"] == deep["others"] == pytest.approx(loss)
    assert result.data["all"]["mean"] == pytest.approx((gain + 2 * loss) / 3)
    # 6 of 18 drawn at random are the six gains once in 18,564.
    assert deep["p"] < 0.002
    assert deep["corrected_p"] < 0.02
    # The last third of 600 bars holds the entries of the last two rounds.
    assert (deep["earlier"]["n"], deep["recent"]["n"]) == (4, 2)
    assert "fall over 15% | 6 6 0 100 | +12.32 -0.65 | +12.32 4, +12.32 2 | " in result.text
    assert "fall under 5% | 12 0 12 0 | -0.65 +12.32 | " in result.text
    assert "all trades | 18 6 12 33 | +3.68 | " in result.text


def test_the_first_lines(post: Callable[..., int]) -> None:
    lines = when_trades(post(PLANTED)).text.splitlines()
    assert lines[0].startswith("Run 1: TEST 1d, 2015-01-01 to ")
    assert "commission 0.20% a side" in lines[0]
    assert lines[1] == "18 trades: 18 long, 0 short."
    assert lines[2] == f"{KNOWN} its own test."
    assert lines[3] == (
        "Each slice describes the bar before the entry; the weekday is that bar's day."
    )


# The state at entry


ENTRIES = [250, 330, 411, 500]


def test_the_entry_bar_is_not_read() -> None:
    df = full_walk(5, 600)
    entries = df["ts"].to_numpy()[ENTRIES]
    before = entry_states(df, entries)
    changed = df.copy()
    changed.loc[411, ["high", "low", "close", "volume"]] = [900.0, 1.0, 500.0, 1e9]
    pd.testing.assert_series_equal(entry_states(changed, entries).loc[2], before.loc[2])
    changed = df.copy()
    changed.loc[410, ["high", "low", "close", "volume"]] = [900.0, 1.0, 1.5, 1e9]
    moved = entry_states(changed, entries).loc[2]
    assert moved[FALL] == "over 15%"
    assert moved["volume"] == "high third"
    assert not moved.equals(before.loc[2])


def test_later_bars_move_no_earlier_trade() -> None:
    df = full_walk(5, 600)
    entries = df["ts"].to_numpy()[ENTRIES]
    changed = df.copy()
    prices = ["open", "high", "low", "close", "volume"]
    changed.loc[411:, prices] = 3 * full_walk(6, 600).loc[411:, prices]
    before, after = entry_states(df, entries), entry_states(changed, entries)
    pd.testing.assert_frame_equal(after.loc[:2], before.loc[:2])
    assert not after.loc[3].equals(before.loc[3])


def test_the_weekday_is_that_of_the_bar_before() -> None:
    df = full_walk(5, 10)
    got = entry_states(df, df["ts"].to_numpy()[[0, 1, 4]])["weekday"]
    # Bar 0 is a Thursday. The trade on it has no bar before it, so it has no state.
    assert got.tolist() == [None, "Thursday", "Sunday"]


def test_a_trade_on_the_first_bar_is_counted_and_in_no_slice() -> None:
    script = 'trades = [{"entry_i": i, "exit_i": i + 1} for i in (0, 3, 8)]'
    result = when_trades(engine_run(full_walk(5, 60), script))
    assert "3 trades: 3 long, 0 short." in result.text
    assert "Entered on the first bar, so in no slice: 1." in result.text
    assert result.data["all"]["n"] == 3
    days = [row["n"] for row in result.data["slices"] if row["question"] == "weekday"]
    assert sum(days) == 2
    # Two trades have a state; the one on the first bar is not counted a second time here.
    assert "200-bar average 2" in result.text


def test_a_run_whose_only_trade_is_on_the_first_bar_has_no_table_and_adds_no_try() -> None:
    run = engine_run(full_walk(5, 60), 'trades = [{"entry_i": 0, "exit_i": 1}]')
    result = when_trades(run)
    lines = result.text.splitlines()
    assert lines[0].startswith("Run 1: TEST 1d, 2015-01-01 to ")
    assert lines[1:] == [
        "1 trade: 1 long, 0 short.",
        f"{KNOWN} its own test.",
        "Entered on the first bar, so in no slice: 1.",
        "UTC days with extended hours; survivors only.",
        "Recorded as run 2; it adds no try, because it chooses nothing.",
    ]
    assert result.data["slices"] == []
    assert earlier_looks(read_rows(), "TEST|1d", "none")[0] == 1


# The figures


def labels_of(words: list[str | None]) -> pd.DataFrame:
    return pd.DataFrame({q: words if q == "wick" else None for q in QUESTIONS}, dtype=object)


def test_a_trade_of_exactly_zero_is_neither_won_nor_lost() -> None:
    returns = np.array([0.02, 0.0, -0.01, 0.03])
    labels = labels_of(["neither", "neither", "neither", "long upper"])
    recent = np.array([False, True, True, True])
    upper, neither = trade_rows(labels, returns, returns, recent, np.random.default_rng(1))
    assert (neither["n"], neither["winners"], neither["losers"]) == (3, 1, 1)
    assert neither["share"] == pytest.approx(1 / 3)
    assert neither["mean"] == pytest.approx(0.01 / 3)
    assert neither["others"] == pytest.approx(0.03)
    assert neither["earlier"] == {"n": 1, "mean": pytest.approx(0.02)}
    assert neither["recent"] == {"n": 2, "mean": pytest.approx(-0.005)}
    # One of the four is drawn; no other lies as far from the mean of 0.01 as 0.03 and -0.01 do.
    assert upper["p"] == pytest.approx(0.5, abs=0.05)


def test_random_results_show_no_more_than_luck() -> None:
    ps = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        df = full_walk(100 + seed, 1500)
        entries = df["ts"].to_numpy()[np.sort(rng.choice(np.arange(210, 1500), 80, replace=False))]
        returns = rng.normal(0, 0.03, 80)
        rows = trade_rows(entry_states(df, entries), returns, returns, np.arange(80) > 53, rng)
        ps += [row["p"] for row in rows]
    assert len(ps) > 400
    assert 0 < np.mean(np.array(ps) < 0.05) <= 0.10


def test_the_recent_part_starts_at_the_split_day_or_the_last_third() -> None:
    ts = START + np.arange(10) * DAY
    # The day itself is recent, at any hour of it: 2015-01-05 is bar 4.
    entries = ts[[2, 3, 4, 7]] + 3600
    assert recent_entries(ts, entries, "2015-01-05").tolist() == [False, False, True, True]
    # Without a day: two thirds of the nine days between the first and the last bar is bar 6.
    for none in (None, ""):
        assert recent_entries(ts, ts[[4, 5, 6, 7]], none).tolist() == [False, False, True, True]


# The text


@pytest.fixture
def every_slice() -> Callable[..., int]:
    def run(step: int = DAY, timeframe: str = "1d", **options: object) -> int:
        side = '"long" if i % 2 else "short"'
        return engine_run(full_walk(11, 2500, step), every(5, side), timeframe, **options)

    return run


def test_all_24_slices_fit_in_the_text(every_slice: Callable[..., int]) -> None:
    result = when_trades(every_slice())
    assert len(slice_lines(result.text)) == 24
    assert len(result.text) < 3000
    assert list(by_slice(result)) == [(q, word) for q, words in QUESTIONS.items() for word in words]
    assert re.search(r"^458 trades: 229 long, 229 short\.$", result.text, re.MULTILINE)
    assert (
        "By luck alone about 1 in 20 has a p under 0.05. The corrected p counts all of them."
        in result.text
    )
    assert "The slices overlap: one effect can show in several." in result.text
    assert "UTC days" in result.text and "survivors only" in result.text
    assert not set(re.findall(r"[a-z]+", result.text.lower())) & set(FORBIDDEN_WORDS)
    assert "last match" not in result.text


def test_thousands_of_trades_with_every_note_still_fit() -> None:
    # It reads the next close and fills far outside the bar, so the headline holds both doubts.
    script = """up = (df.close.shift(-1) > df.close).to_numpy()
trades = [{"entry_i": i, "exit_i": i + 1, "direction": "long" if up[i] else "short",
           "entry": float(df.high[i] * 1.5)} for i in range(len(df) - 3)]"""
    result = when_trades(engine_run(full_walk(11, 5000, 3600), script, "1h"))
    assert "Look-ahead suspected" in result.text and "outside their bar" in result.text
    assert len(result.data["slices"]) == 24
    assert len(slice_lines(result.text.replace("|", " | "))) == 24
    assert len(result.text) < 3000


def test_bars_that_are_not_days_are_said(every_slice: Callable[..., int]) -> None:
    said = "The number of bars in a slice counts 1h bars, not days."
    hourly = when_trades(every_slice(3600, "1h")).text
    assert said in hourly
    assert len(hourly) < 3000
    assert "not days" not in when_trades(every_slice()).text


def test_a_commission_of_0_is_said(every_slice: Callable[..., int]) -> None:
    assert "not after costs" in when_trades(every_slice(commission_pct=0)).text.splitlines()[0]


# The ledger


def test_one_row_that_counts_its_slices_and_the_run_stays(
    every_slice: Callable[..., int],
) -> None:
    run = every_slice()
    original = ledger_path().read_bytes()
    first = when_trades(run)
    slices = len(first.data["slices"])
    assert first.text.endswith(f"Recorded as run 2; it adds {slices} tries on this market.")
    assert ledger_path().read_bytes().startswith(original)
    rows = read_rows()
    assert [(row["kind"], row["variants"]) for row in rows] == [("run", 1), ("look", slices)]
    assert (rows[1]["look"], rows[1]["options"]) == ("when_trades", {"run": 1})
    tries = earlier_looks(rows, "TEST|1d", "none")[0]
    assert tries == 1 + slices
    again = when_trades(run)
    assert again.data == first.data
    assert earlier_looks(read_rows(), "TEST|1d", "none")[0] == tries


def test_a_run_without_trades_is_one_sentence_and_no_row() -> None:
    run = engine_run(full_walk(5, 60), "trades = []")
    assert when_trades(run).text == "Run 1 made no trades, so there is nothing to compare."
    assert len(read_rows()) == 1


def test_what_cannot_be_opened_is_the_sentence_of_the_run(
    every_slice: Callable[..., int], state: Path
) -> None:
    assert "No run is recorded yet" in str(when_trades(1))
    run = every_slice()
    assert str(when_trades(9)) == "There is no run 9. The newest run is 1."
    when_trades(run)
    assert "Run 2 is not a backtest" in str(when_trades(2))
    next((state / "results").iterdir()).unlink()
    assert "is damaged or missing" in str(when_trades(run))
    assert len(read_rows()) == 2


# Trades that held no money


def test_a_trade_beside_one_with_the_whole_account_is_said_and_not_counted() -> None:
    spans = ((1, 5), (2, 4), (6, 8))
    script = f"trades = [{{'entry_i': i, 'exit_i': j}} for i, j in {spans}]"
    result = when_trades(engine_run(full_walk(5, 60), script))
    alone = when_trades(engine_run(full_walk(5, 60), script.replace("(2, 4), ", "")))
    lines = result.text.splitlines()
    assert lines[1] == "2 trades: 2 long, 0 short."
    assert lines[2] == (
        "1 more trade started while all the money was in use and held none, so not counted here."
    )
    assert (result.data["empty"], alone.data["empty"]) == (1, 0)
    assert result.data["all"] == alone.data["all"]
    assert "held none" not in alone.text


def test_a_run_whose_trades_all_held_nothing_is_one_sentence_and_no_row() -> None:
    script = 'trades = [{"entry_i": i, "exit_i": i + 1, "qty": 0} for i in (3, 8)]'
    run = engine_run(full_walk(5, 60), script)
    said = "No trade of run 1 held any money, so there is nothing to compare."
    assert when_trades(run).text == said
    assert len(read_rows()) == 1


def test_thousands_of_trades_beside_as_many_that_held_nothing_still_fit() -> None:
    # Both fills lie far outside their bars and the side reads the exit, so the headline holds both
    # doubts, and each trade gains, so the account never runs out.
    script = """price = (df.high * 1.5).to_numpy()
trades = [{"entry_i": i, "exit_i": i + 2, "entry": price[i], "exit": price[i + 2],
           "direction": "long" if price[i + 2] > price[i] else "short"}
          for i in range(len(df) - 3)]"""
    result = when_trades(engine_run(full_walk(11, 5000, 3600), script, "1h"))
    assert "Look-ahead suspected" in result.text and "outside their bar" in result.text
    assert result.data["empty"] > 2000 and "held none" in result.text
    assert len(result.text) < 3000
