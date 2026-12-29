"""`state_on` and `only_calm`: states known at the close, and a recorded run held to them.

The two-state market is planted, so the true states are known. Each case with a run makes a real
one through our engine, then reads the printed text, the figures and the ledger.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.recorded import SURVIVORS
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.research import market_state
from alpha_terminal.research.calm import CALM, ONE_STATE, STORMY, fit_switch, states
from alpha_terminal.research.market_state import only_calm, state_on
from alpha_terminal.setup_lab import setup_lab
from alpha_terminal.setup_lab import states as setup_states

SPREADS, MEANS = (0.007, 0.02), (0.0006, -0.004)
EVERY_TEN = """trades = [{"entry_i": i, "exit_i": i + 5} for i in range(501, 2482, 10)]"""


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    market_state._FITS.clear()
    return folder


def market(seed: int = 5, size: int = 2500) -> pd.DataFrame:
    """Daily bars that are calm and rise a little, or stormy and fall."""
    rng, stormy = np.random.default_rng(seed), np.zeros(size, dtype=int)
    for i in range(1, size):
        change = rng.random() < (0.01, 0.03)[stormy[i - 1]]
        stormy[i] = 1 - stormy[i - 1] if change else stormy[i - 1]
    moves = rng.normal(np.array(MEANS)[stormy], np.array(SPREADS)[stormy])
    moves[0] = 0
    close = 100 * np.cumprod(1 + moves)
    opened = np.r_[100.0, close[:-1]]
    return pd.DataFrame(
        {
            "ts": 1262304000 + np.arange(size) * 86400,
            "open": opened,
            "high": np.maximum(opened, close),
            "low": np.minimum(opened, close),
            "close": close,
            "volume": 1e3,
        }
    )


@pytest.fixture(scope="module")
def bars() -> pd.DataFrame:
    return market()


def backtest(bars: pd.DataFrame, script: str = EVERY_TEN, frame: str = "1d", **options) -> int:
    AlphaEngine().run(script, bars, "TEST", frame, {"commission_pct": 0.1, **options})
    return len(read_rows())


def test_the_carried_fit_gives_the_same_states_each_time(bars: pd.DataFrame) -> None:
    close = bars["close"].to_numpy()[:1300]
    first, second = states(close, fit_switch), states(close, fit_switch)
    assert first[0].tolist() == second[0].tolist() and first[1] == second[1]


def test_the_columns_are_those_of_the_model_and_of_setup_lab(bars: pd.DataFrame) -> None:
    given = bars.iloc[:800].set_axis(range(7, 807))
    found = state_on(given)
    assert list(found.columns) == ["state", "average", "volatility"]
    assert found.index.equals(given.index)
    assert set(found["state"][:500]) == {None}
    assert set(found["state"][500:]) <= {CALM, STORMY}
    table = setup_states.states(given)
    assert found["average"].tolist() == table["200-bar average"].tolist()
    assert found["volatility"].tolist() == table["volatility"].tolist()
    assert found.attrs["unsettled"] == 0


def test_later_bars_change_no_earlier_state() -> None:
    long = market(2, 1500)
    whole = state_on(long)
    assert state_on(long.iloc[:900]).equals(whole.iloc[:900])
    later = long.copy()
    later.loc[900:, ["open", "high", "low", "close"]] *= 3
    market_state._FITS.clear()
    assert state_on(later).iloc[:900].equals(whole.iloc[:900])


def test_the_state_is_a_filter_in_setup_lab_without_a_second_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def counted(past: np.ndarray):
        calls.append(past.tobytes())
        return fit_switch(past)

    monkeypatch.setattr(market_state, "fit_switch", counted)

    def rule(df: pd.DataFrame) -> np.ndarray:
        up = (df["close"] > df["close"].shift(3)).to_numpy()
        return up & (state_on(df)["state"] == "calm").to_numpy()

    found = setup_lab(market(3, 1200), rule, symbol="TEST", warmup=500)
    assert found.data["lookahead"]["checked"] > 0
    assert (found.data["lookahead"]["flags"], found.data["lookahead"]["errors"]) == ([], 0)
    moves = market(3, 1200)["close"].pct_change().to_numpy()[1:]
    assert calls[:3] == [moves[:count].tobytes() for count in (499, 751, 1003)]
    # Only moves that the look-ahead check changed are fitted again, and each of them once.
    assert len(set(calls)) == len(calls)


def test_the_kept_fits_stay_few() -> None:
    for number in range(3 * market_state.KEEP_FITS):
        market_state._kept_fit(np.full(3, float(number)))
    assert len(market_state._FITS) <= market_state.KEEP_FITS


def test_a_planted_loss_in_storms_is_seen(bars: pd.DataFrame) -> None:
    found = only_calm(backtest(bars))
    own, calm, average, volatility = found.data["rows"]
    assert calm["return"] > own["return"]
    low, high = found.data["states"]["range"]
    assert 0 < low < found.data["states"]["gap"] < high
    assert own["trades"] == 199 and calm["trades"] < 199
    assert "The difference is" in found.text and "told apart" not in found.text.split("Now")[0]
    assert average["trades"] < 199 and volatility["trades"] < 199
    assert found.data["left_out"] == 0


def test_the_first_row_is_the_run_itself_when_no_trade_is_left_out(bars: pd.DataFrame) -> None:
    found = only_calm(backtest(bars))
    row = found.data["rows"][0]
    readings = read_rows()[0]["readings"]
    assert row["fall"] * 100 == pytest.approx(readings["maxDrawdownPct"])
    assert row["trades"] == readings["totalTrades"]
    # The run's own Sharpe also counts the 500 flat bars before the first known state.
    returns = 1999
    assert row["sharpe"] == pytest.approx(
        readings["sharpeRatio"] * np.sqrt(2499 / returns), rel=0.02
    )


def test_a_trade_is_judged_on_the_bar_before_its_entry(bars: pd.DataFrame) -> None:
    seen = state_on(bars)["state"].tolist()
    turns = [i for i in range(502, 2400) if (seen[i - 1], seen[i]) == (CALM, STORMY)]
    back = [i for i in range(502, 2400) if (seen[i - 1], seen[i]) == (STORMY, CALM)]
    script = 'trades = [{{"entry_i": i, "exit_i": i + 1}} for i in {}]'
    kept = only_calm(backtest(bars, script.format(turns))).data["rows"][1]
    assert kept["trades"] == len(turns) > 0
    gone = only_calm(backtest(bars, script.format(back))).data["rows"][1]
    assert gone["trades"] == 0 and len(back) > 0


def test_each_filter_keeps_the_trades_its_words_say(bars: pd.DataFrame) -> None:
    rows = only_calm(backtest(bars)).data["rows"]
    before = state_on(bars).iloc[[i - 1 for i in range(511, 2482, 10)]]
    first = state_on(bars).iloc[500]  # the trade of bar 501
    before = pd.concat([before, first.to_frame().T])
    wanted = [
        (before["state"] == CALM).sum(),
        (before["average"] == "above").sum(),
        before["volatility"].isin(["calm third", "middle third"]).sum(),
    ]
    assert [row["trades"] for row in rows[1:]] == wanted


def test_trades_before_the_first_known_state_are_counted_and_left_out(bars: pd.DataFrame) -> None:
    script = 'trades = [{"entry_i": i, "exit_i": i + 5} for i in range(101, 2482, 10)]'
    found = only_calm(backtest(bars, script))
    assert found.data["left_out"] == 40
    assert found.data["rows"][0]["trades"] == 199
    first = pd.Timestamp(int(bars["ts"][500]), unit="s")
    assert f"from {first:%Y-%m-%d}" in found.text and "40 earlier trades" in found.text


def test_a_script_that_drops_rows_is_read_on_the_bars_it_kept(bars: pd.DataFrame) -> None:
    script = (
        'df["m"] = df.close.rolling(20).mean()\ndf.dropna(inplace=True)\n'
        'trades = [{"entry_i": i, "exit_i": i + 5} for i in range(501, 2470, 10)]'
    )
    found = only_calm(backtest(bars, script))
    kept = bars.iloc[19:].reset_index(drop=True)
    calm = state_on(kept)["state"] == CALM
    wanted = sum(bool(calm[i - 1]) for i in range(501, 2470, 10))
    assert found.data["rows"][1]["trades"] == wanted


def test_commission_changes_no_number_of_trades(bars: pd.DataFrame) -> None:
    free, paid = (only_calm(backtest(bars, commission_pct=pct)) for pct in (0, 0.1))
    counts = [[row["trades"] for row in found.data["rows"]] for found in (free, paid)]
    assert counts[0] == counts[1]
    assert "not after costs" in free.text and "commission 0.10% a side" in paid.text
    assert free.data["rows"][0]["return"] > paid.data["rows"][0]["return"]


def test_today_is_read_from_the_newest_bar(bars: pd.DataFrame) -> None:
    found = only_calm(backtest(bars))
    seen = state_on(bars)["state"].tolist()
    lasted = next(k for k in range(1, 2500) if seen[-1 - k] != seen[-1])
    day = pd.Timestamp(int(bars["ts"].iloc[-1]), unit="s")
    word = "bar" if lasted == 1 else "bars"
    assert f"Now ({day:%Y-%m-%d}): {seen[-1]}, for {lasted} {word}" in found.text
    share = np.mean([s == CALM for s in seen[500:]])
    assert f"{share:.0%} of the bars were calm" in found.text
    calm, stormy = found.data["moves"]
    # The newest fit is that of bar 500 + 7 x 252 = 2264; it saw the 2263 moves before it.
    newest = fit_switch(bars["close"].pct_change().to_numpy()[1:2264])
    assert (calm, stormy) == pytest.approx(tuple(np.sqrt(newest.variances)), rel=1e-6)
    assert calm == pytest.approx(0.007, rel=0.15) and stormy == pytest.approx(0.02, rel=0.15)


def test_a_trade_without_cash_is_no_result_of_its_state(bars: pd.DataFrame) -> None:
    """Each trade has a twin on the same bar; the first takes the whole account."""
    twins = (
        """trades = [{"entry_i": i, "exit_i": i + 5} for i in range(501, 2482, 10) for _ in "ab"]"""
    )
    one, two = (only_calm(backtest(bars, script)).data for script in (EVERY_TEN, twins))
    assert two["rows"][0]["trades"] == 2 * one["rows"][0]["trades"]
    for key in ("calm", "stormy", "gap"):
        assert two["states"][key] == pytest.approx(one["states"][key])


def test_a_market_in_which_no_fit_settles_is_one_sentence(
    bars: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(market_state, "fit_switch", lambda past: None)
    text = str(only_calm(backtest(bars)))
    assert "No yearly fit found two states" in text and "\n" not in text
    assert len(read_rows()) == 1


def test_the_figures_of_a_row_by_hand() -> None:
    """600 bars that stand still at first; one trade from 100 to 110 without costs."""
    close = np.full(600, 100.0)
    close[551:] = 110.0
    bars = pd.DataFrame({"ts": np.arange(600) * 86400, "close": close})
    trade = market_state.Trade(0, 0, "long", 100.0, 110.0, float("nan"), 0.0, 0.0, 0)
    trade._entry_i, trade._exit_i = 550, 560
    rec = SimpleNamespace(capital=1000.0, cost_pct=0.0, per_year=365.25)
    row, returns, (booked,) = market_state._booked(rec, [trade], bars, 500)
    assert booked.pnl_pct == pytest.approx(10) and np.isnan(trade.qty)
    assert len(returns) == 99 and returns.idxmax() == 551 * 86400
    assert row["return"] == pytest.approx(1.1 ** (365.25 / 99) - 1)
    assert row["held"] == pytest.approx(10 / 100) and row["fall"] == 0
    mean, spread = 0.1 / 99, np.sqrt((0.1**2 - 0.1**2 / 99) / 98)
    assert row["sharpe"] == pytest.approx(mean / spread * np.sqrt(365.25))


def test_a_figure_that_rounds_to_nothing_has_no_minus() -> None:
    shown = [market_state._shown(v, ".1f") for v in (-0.04, 0.04, -0.06, -10.0)]
    assert shown == ["0.0", "0.0", "-0.1", "-10.0"]
    assert market_state._shown(-0.0004, ".1%") == "0.0%"


def test_few_trades_in_one_state_are_named(bars: pd.DataFrame) -> None:
    script = 'trades = [{"entry_i": i, "exit_i": i + 5} for i in range(501, 600, 10)]'
    found = only_calm(backtest(bars, script))
    assert "Fewer than 10 trades in one of the states." in found.text
    assert found.data["states"] is None


@pytest.mark.parametrize(
    ("made", "said"),
    [
        (lambda: backtest(market(), "trades = []"), "Run 1 made no trades"),
        (lambda: backtest(market(5, 400), 'trades = [{"entry_i": 9, "exit_i": 20}]'), "400 bars"),
        (lambda: backtest(market(), 'trades = [{"entry_i": 9, "exit_i": 20}]'), "every trade"),
        (lambda: backtest(market(), "trades = []") + 6, "There is no run 7"),
    ],
)
def test_what_cannot_be_read_is_one_sentence_and_no_row(made, said: str) -> None:
    number = made()
    before = ledger_path().read_bytes()
    text = str(only_calm(number))
    assert said in text and "\n" not in text
    assert ledger_path().read_bytes() == before


def test_an_hourly_run_is_one_sentence(bars: pd.DataFrame) -> None:
    hours = bars.assign(ts=1262304000 + np.arange(2500) * 3600)
    number = backtest(hours, frame="1h")
    assert "daily" in str(only_calm(number))
    assert len(read_rows()) == number


def test_one_look_with_three_tries_and_the_run_unchanged(bars: pd.DataFrame) -> None:
    number = backtest(bars)
    before = ledger_path().read_bytes()
    found = only_calm(number)
    assert ledger_path().read_bytes().startswith(before)
    (_, look) = read_rows()
    assert (look["kind"], look["look"], look["variants"]) == ("look", "only_calm", 3)
    yearly = [row["sharpe"] for row in found.data["rows"][1:]]
    per_year = read_rows()[0]["bars_per_year"]
    assert np.array(look["variant_sharpes"]) * np.sqrt(per_year) == pytest.approx(yearly)
    assert str(only_calm(number)).rsplit("\n", 1)[0] == found.text.rsplit("\n", 1)[0]


def test_the_words_of_the_text(bars: pd.DataFrame) -> None:
    text = str(only_calm(backtest(bars)))
    for sentence in (
        "Trades were left out; none was added.",
        "A script that waits for its own exit might have taken another trade instead.",
        "Three filters were looked at after the run was known.",
        "When the two moves are close to each other, the states mean little.",
        SURVIVORS,
    ):
        assert sentence in text
    assert len(text) < 2500
    words = set(re.findall(r"[a-z]+", text.lower()))
    assert not words & {*FORBIDDEN_WORDS, "good", "bad", "better", "worse", "certified"}


ON_1501 = 'trades = [{"entry_i": i, "exit_i": i + 5} for i in range(501, 1990, 10)]'


def steady_market(*parts: tuple[float, int]) -> pd.DataFrame:
    """Bars with moves of these volatilities and lengths, around a mean of 0."""
    rng = np.random.default_rng(500)
    moves = np.concatenate([rng.normal(0, spread, size) for spread, size in parts])
    close = 100 * np.cumprod(1 + np.r_[0.0, moves])
    ts = 1262304000 + np.arange(len(close)) * 86400
    same = dict.fromkeys(("open", "high", "low", "close"), close)
    return pd.DataFrame({"ts": ts, **same, "volume": 1e3})


def test_a_market_with_one_state_keeps_every_trade() -> None:
    steady = steady_market((0.01, 2000))
    table = state_on(steady)
    assert set(table["state"][500:]) == {ONE_STATE}
    found = only_calm(backtest(steady, ON_1501))
    own, kept, *_ = ({**row, "gap": None} for row in found.data["rows"])
    assert own["trades"] == 149 and kept == own
    assert "\nNot in a storm " in found.text and "Calm only" not in found.text
    assert (
        "On 1,501 of 1,501 bars the model found no two states: this market moved the same all the "
        "time, so there was nothing to filter."
    ) in found.text
    (now,) = [line for line in found.text.split("\n") if line.startswith("Now ")]
    assert "one state, for 1501 bars" in now and "%" not in now
    assert found.data["moves"] is None and found.data["states"] is None
    assert "always finds two states" not in found.text
    assert read_rows()[-1]["variants"] == 3


def test_a_trade_of_one_state_is_kept_and_in_neither_mean() -> None:
    mixed = steady_market((0.01, 1000), *((0.005, 250), (0.03, 250)) * 2)
    found = only_calm(backtest(mixed, ON_1501, commission_pct=0))
    entry = np.arange(501, 1990, 10)
    before = state_on(mixed)["state"].to_numpy()[entry - 1]
    assert found.data["rows"][1]["trades"] == (before != STORMY).sum() > (before == CALM).sum()
    # The bars open at their close, so a trade makes the move between the two closes.
    close = mixed["close"].to_numpy()
    made = (close[entry + 5] / close[entry] - 1) * 100
    for word in (CALM, STORMY):
        assert found.data["states"][word] == pytest.approx(made[before == word].mean())
    assert "On 756 of 1,501 bars the model found no two states" in found.text
    assert "Calm days move about" in found.text
