"""The second half of the setups as the owner asks for them: versions, a filter, a rare setup."""

from __future__ import annotations

import re

import alpha_terminal.setup_lab.load as load_module
import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.ideas.find import run_idea
from alpha_terminal.ideas.library import find_record
from alpha_terminal.ideas.setup_notes import ANY_WORDS, FILTER_WORDS
from alpha_terminal.setup_lab import load_bars, setup_lab
from alpha_terminal.terminal_api import TerminalApi

pytestmark = pytest.mark.usefixtures("state")

BARS = 1500
HINT = "Few matches here. Ask for all stocks:"


def wild(seed: int = 8) -> pd.DataFrame:
    """A market that moves 3% a day, so that it falls 25% now and then."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0, 0.03, BARS)))
    open_ = np.r_[100.0, close[:-1]]
    days = pd.date_range("2018-01-01", periods=BARS, freq="D")
    frame = pd.DataFrame({"ts": days.as_unit("s").asi8, "open": open_})
    return frame.assign(
        high=np.maximum(open_, close) * 1.005,
        low=np.minimum(open_, close) * 0.995,
        close=close,
        volume=rng.lognormal(10, 0.6, BARS),
    )


def with_jumps(count: int) -> pd.DataFrame:
    """Flat bars with `count` jumps of 10% on ten times the volume, each 40 bars after the last."""
    move, volume = np.zeros(BARS), np.full(BARS, 1000.0)
    at = 60 + 40 * np.arange(count)
    move[at], volume[at] = 0.10, 10_000.0
    close = 100 * np.exp(np.cumsum(move))
    days = pd.date_range("2018-01-01", periods=BARS, freq="D")
    prices = {"open": close, "high": close * 1.001, "low": close * 0.99, "close": close}
    return pd.DataFrame({"ts": days.as_unit("s").asi8, **prices, "volume": volume})


@pytest.fixture
def terminal(monkeypatch: pytest.MonkeyPatch) -> dict[str, pd.DataFrame]:
    """A terminal that has the bars put into this dictionary, else a wild market."""
    held: dict[str, pd.DataFrame] = {}

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/instruments":
            return httpx.Response(200, json=[])
        bars = held.get(request.url.params.get("symbol", ""), wild())
        return httpx.Response(200, json={"candles": bars.to_numpy().tolist()})

    def fake() -> TerminalApi:
        client = httpx.Client(transport=httpx.MockTransport(answer), base_url="http://127.0.0.1")
        return TerminalApi(client=client)

    monkeypatch.setattr(load_module, "TerminalApi", fake)
    return held


def test_the_depths_of_a_fall_stand_by_size(terminal: dict) -> None:
    text = run_idea("bounce-after-a-fall", symbol="AAA")
    lines = [line for line in text.splitlines() if line.startswith("AAA")]
    versions = [re.search(r"^AAA\W+(\d+)\b", line)[1] for line in lines]
    assert versions == ["5", "10", "15", "20", "25"]
    rows = read_rows()
    assert len(rows) == 5
    assert {row["market"] for row in rows} == {"AAA|1d"}
    assert text.index("a deeper one can have more matches") < text.index(lines[0])
    assert FILTER_WORDS not in text
    assert len(text) < 3000


def test_a_filter_is_read_by_the_difference_of_its_two_sides(terminal: dict) -> None:
    text = run_idea("big-move-by-volume", symbol="AAA")
    assert len(read_rows()) == 3  # the difference is no look of its own
    record = find_record("big-move-by-volume")
    space = {"pd": pd, "np": np}
    exec(record.run.code, space)
    sides = [
        setup_lab(
            load_bars("AAA"),
            lambda df, side=side: space["rule"](df, version=side),
            symbol="AAA",
            warmup=record.run.warmup,
            horizons=(5, 20),
        ).data["horizons"]
        for side in ("heavy", "usual")
    ]
    for h in (5, 20):
        (line,) = [x for x in text.splitlines() if x.startswith(f'AAA h={h}: "heavy" less "usual"')]
        diff = (sides[0][h]["mean"] - sides[1][h]["mean"]) * 100
        assert f" {diff:+.2f}%," in line
        assert line.endswith(f"; n={sides[0][h]['n']} and {sides[1][h]['n']}.")
    assert text.count(FILTER_WORDS) == text.count(ANY_WORDS) == 1
    assert len(text) < 3000


def test_one_version_has_no_difference(terminal: dict) -> None:
    text = run_idea("big-move-by-volume", symbol="AAA", version="heavy")
    assert FILTER_WORDS not in text
    assert len(read_rows()) == 1


def test_a_filter_that_leaves_one_side_empty(terminal: dict) -> None:
    terminal["AAA"] = with_jumps(20)  # each big day comes on heavy volume
    text = run_idea("big-move-by-volume", symbol="AAA")
    assert text.count('no difference, because "usual" has no complete match') == 2


@pytest.mark.parametrize(("jumps", "said"), [(3, 1), (30, 0)])
def test_a_rare_setup_points_to_all_stocks(terminal: dict, jumps: int, said: int) -> None:
    terminal["AAA"] = with_jumps(jumps)
    text = run_idea("jump-on-heavy-volume", symbol="AAA")
    assert f"{jumps} separate matches" in text
    assert text.count(f'{HINT} run_idea("jump-on-heavy-volume", group="stocks").') == said


def test_a_common_setup_has_no_hint(terminal: dict) -> None:
    terminal["AAA"] = with_jumps(0)
    assert HINT not in run_idea("trend-template", symbol="AAA")


def test_the_trend_template_says_how_its_days_are_counted(terminal: dict) -> None:
    # A price that only rises: the rule is true on each bar from the first with 252 bars.
    close = 100.0 + np.arange(400)
    days = pd.date_range("2018-01-01", periods=400, freq="D").as_unit("s").asi8
    prices = dict.fromkeys(("open", "high", "low", "close"), close)
    terminal["AAA"] = pd.DataFrame({"ts": days, **prices, "volume": 1000.0})
    text = run_idea("trend-template", symbol="AAA")
    assert "So trades that do not overlap are counted: the next match counts from" in text
    assert "When the answer says so, trades that do not overlap are counted instead." in text


# --- two rules by hand that the drawn examples leave out ---------------------------------------


def last_answer(closes: np.ndarray) -> tuple[bool, int]:
    """What the trend template says of the last bar, and on how many bars it is true."""
    days = pd.date_range("2018-01-01", periods=len(closes), freq="D").as_unit("s").asi8
    df = pd.DataFrame({"ts": days, **dict.fromkeys(("open", "high", "low", "close"), closes)})
    space = {"pd": pd, "np": np}
    exec(find_record("trend-template").run.code, space)
    found = np.asarray(space["rule"](df))
    return bool(found[-1]), int(found.sum())


def test_the_trend_template_needs_all_its_conditions() -> None:
    # From 100 up by 1 a bar: all is true from bar 251 on, the first with 252 bars.
    assert last_answer(100.0 + np.arange(300)) == (True, 49)
    # From 1,000 up by 1 a bar the price never gets 30% above the low of 252 bars.
    assert last_answer(1000.0 + np.arange(300)) == (False, 0)
    # A spike 201 to 221 bars ago: all is true but one, the 200-bar average is under that of
    # 21 bars ago. The spike of 180 is no more than a third above the last close of 140.
    ramp = np.linspace(101.0, 140.0, 150)
    spike = np.r_[np.full(200, 100.0), np.full(21, 180.0), np.full(50, 100.0), ramp]
    assert last_answer(spike)[0] is False
    assert last_answer(np.where(spike == 180.0, 100.0, spike))[0] is True


def test_the_place_of_the_close_in_the_bar() -> None:
    def trades(*places: float) -> list[dict]:
        closes = 99.0 + 2.0 * np.array(places)
        days = pd.date_range("2018-01-01", periods=len(closes), freq="D").as_unit("s").asi8
        df = pd.DataFrame({"ts": days, "high": 101.0, "low": 99.0, "close": closes})
        space = {"df": df, "params": {}}
        exec(find_record("low-close-in-range").run.code, space)
        return space["trades"]

    assert trades(0.5, 0.25, 0.5, 0.5) == []
    assert trades(0.5, 0.15, 0.75, 0.85, 0.5, 0.5) == [{"entry_i": 2, "exit_i": 4}]
