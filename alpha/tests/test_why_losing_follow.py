"""`why_losing` for an idea followed on paper: planted days, the journal beside the rerun, words.

Every case tests, saves and follows an idea through the real app, and lets the `lse` provider show
more bars. The backtest has 120 bars; day k is the k-th day after the start of the follow.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine import clean
from alpha_terminal.engine.ledger import ledger_path, read_rows
from alpha_terminal.engine.loss_parts import how_common
from alpha_terminal.follow import follow, update_follows
from alpha_terminal.ideas.saved import save_idea
from alpha_terminal.launcher import build_app
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.setup_lab import setup_lab
from alpha_terminal.terminal_api import TerminalApi
from alpha_terminal.why_losing import why_losing
from fastapi.testclient import TestClient
from paper_steps import Steps

NAME = "Turn of the month on SPY"
FIRST, DAY = 1577836800, 86400  # 2020-01-01
BACKTEST = 120
HOLD = 'trades = [{"entry_i": 1, "exit_i": len(df) - 1}]'
EVERY_10 = """trades = [{"entry_i": i, "exit_i": min(i + 8, len(df) - 1)}
          for i in range(1, len(df) - 1, 10)]"""


def on(k: int) -> str:
    """The date of day k; day 0 is the start of the follow."""
    return f"{datetime.fromtimestamp(FIRST + (BACKTEST - 1 + k) * DAY, UTC):%Y-%m-%d}"


class Bars:
    """The `lse` provider: the first `shown` bars of moves that a test may change."""

    name = "lse"

    def __init__(self) -> None:
        self.moves = np.full(BACKTEST + 40, 0.001)
        self.moves[:BACKTEST] = np.random.default_rng(2).normal(0.002, 0.004, BACKTEST)
        self.shown = BACKTEST

    def plant(self, first: int, last: int, move: float) -> None:
        self.moves[BACKTEST - 1 + first : BACKTEST + last] = move

    def configured(self) -> bool:
        return True

    def candles(self, symbol: str, timeframe: str, **kwargs: object) -> pd.DataFrame:
        close = 100 * np.cumprod(1 + self.moves)
        opened = np.r_[100.0, close[:-1]]
        high, low = np.maximum(opened, close), np.minimum(opened, close)
        ts = FIRST + np.arange(len(close)) * DAY
        prices = {"open": opened, "high": high, "low": low, "close": close, "volume": 1e3}
        return pd.DataFrame({"ts": ts, **prices}).iloc[: self.shown]


@pytest.fixture(autouse=True)
def _own_state(state: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clean, "lookup", lambda symbol: "crypto")


@pytest.fixture
def bars() -> Bars:
    return Bars()


@pytest.fixture
def client(bars: Bars) -> TestClient:
    app = build_app()
    app.state.registry.register(bars)
    return TestClient(app, base_url="http://127.0.0.1")


@pytest.fixture
def api(client: TestClient) -> TerminalApi:
    return TerminalApi(client=client)


@pytest.fixture
def start(client: TestClient, api: TerminalApi) -> Callable[..., None]:
    """Test a script through the app, save the run and follow it."""

    def make(script: str = HOLD, name: str = NAME, **options: object) -> None:
        body = {"provider": "lse", "symbol": "BTC/USD", "timeframe": "1d", "script": script}
        client.post("/api/backtest", json={**body, "options": {"commission_pct": 0, **options}})
        save_idea(name, run=read_rows()[-1]["run_index"], api=api)
        assert "is followed on paper" in follow(name, api=api)

    return make


@pytest.fixture
def show(bars: Bars, api: TerminalApi) -> Callable[[int], None]:
    """Show the bars up to day k and write the missing days, as the daily scan does."""

    def to(k: int) -> None:
        bars.shown = BACKTEST + k
        assert "new day" in " ".join(update_follows(api))

    return to


def journal(state: Path) -> Path:
    return state / "follow" / "journal.jsonl"


def written(state: Path) -> dict[str, float]:
    rows = [json.loads(line) for line in journal(state).read_text().splitlines()]
    return {row["day"]: row["return"] for row in rows if row["type"] == "day"}


def first_line(text: object) -> str:
    return str(text).split("\n")[0]


def test_a_planted_fall_is_the_market_on_the_planted_days(start, show, bars, api, state) -> None:
    bars.plant(10, 20, -0.01)
    start()
    for k in range(1, 31):
        show(k)
    before = journal(state).read_bytes(), ledger_path().read_bytes()
    found = why_losing(NAME, api=api)
    assert first_line(found).startswith("The largest cause is the market's fall: about ")
    lost = 1 - 0.99**11
    assert (
        f"From the close of {on(9)} to the close of {on(20)} (11 bars) the rerun lost {lost:.1%}"
        in found.text
    )
    assert (found.data["from"], found.data["to"], found.data["days"]) == (on(9), on(20), 30)
    assert found.data["lost"] == pytest.approx(lost)
    assert "Paper only. No order was sent." in found.text
    assert "than the journal" not in found.text and "are followed. That" not in found.text
    assert "The redrawn histories use" not in found.text and "Recorded as" not in found.text
    assert (journal(state).read_bytes(), ledger_path().read_bytes()) == before
    assert len(found.text) < 3000
    assert not set(FORBIDDEN_WORDS) & set(re.findall(r"[a-z]+", found.text.lower()))


def test_a_day_the_source_changed_later_is_named_and_the_journal_is_the_record(
    start, show, bars, api, state
) -> None:
    bars.plant(26, 30, -0.01)
    start()
    show(30)
    bars.plant(30, 30, -0.03)
    before = journal(state).read_bytes()
    found = why_losing(NAME, api=api)
    own = 1 - math.prod(1 + ret for day, ret in written(state).items() if on(25) < day <= on(30))
    assert own == pytest.approx(1 - 0.99**5)
    assert "On 1 day since the start the rerun gives another return than the journal" in found.text
    assert (
        f"The journal is the record: its paper account lost {own:.1%} in this stretch."
        in found.text
    )
    assert "The shares come from the rerun." in found.text
    assert found.data["journal_lost"] == pytest.approx(own)
    assert found.data["lost"] == pytest.approx(1 - 0.99**4 * 0.97)
    assert journal(state).read_bytes() == before


def test_a_trade_that_was_written_afterwards_is_no_loss_of_the_paper_account(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps = Steps(monkeypatch, before=120)
    steps.follow("B")
    steps.each_day()
    found = why_losing("B", api=steps.api)
    assert "the rerun lost 11.5%" in found.text
    assert "On 3 days since the start the rerun gives another return than the journal" in found.text
    assert "its paper account lost 0.0% in this stretch." in found.text
    assert (found.data["days_differ"], found.data["journal_lost"]) == (3, 0)


def test_days_the_scan_has_not_written_yet_are_named(start, show, bars, api) -> None:
    bars.plant(24, 27, -0.01)
    start()
    show(25)
    bars.shown += 2
    found = why_losing(NAME, api=api)
    assert "2 days since the start are not in the journal yet" in found.text
    assert found.data["days"] == 27
    assert "than the journal" not in found.text


def test_a_trade_that_is_open_now_counts_up_to_the_last_close(start, show, bars, api) -> None:
    # The trades begin on bars 1, 11, ..., 141; bar 141 is day 22, and its trade is open on day 25.
    bars.plant(22, 25, -0.02)
    start(EVERY_10, commission_pct=0.1)
    show(25)
    found = why_losing(NAME, api=api)
    # The commission of the closing on the added bar is not a loss of any followed day.
    assert found.data["to"] == on(25)
    assert found.data["worst_trades"][0]["exit"] == "still open"
    # The account in the trade is the one before its bar, less the fee: 0.1% of the account.
    assert found.data["worst_trades"][0]["result"] == pytest.approx(-0.08, abs=0.002)
    assert re.search(rf"{on(22)}  still open  long  -[78]\.\d%", found.text)
    assert found.text.count("still open") == 1


def test_the_fall_is_not_in_the_redrawn_days(start, show, bars, api) -> None:
    bars.moves[:BACKTEST] = 0.002  # a backtest that never fell
    bars.plant(10, 20, -0.01)
    start()
    show(25)
    found = why_losing(NAME, api=api)
    assert "In 0 of 100 redrawn stretches of 25 days the backtest fell at least this" in found.text
    assert found.data["how_common"] == 0


def test_how_common_in_a_shorter_stretch_is_repeatable_and_rarer() -> None:
    returns = np.random.default_rng(5).normal(0.0003, 0.01, 1000)
    short = how_common(returns, 0.05, 7, length=25)
    assert short == how_common(returns, 0.05, 7, length=25)
    assert 0 < short < how_common(returns, 0.05, 7)


def test_few_days_are_said(start, show, bars, api) -> None:
    bars.plant(5, 8, -0.01)
    start()
    show(12)
    found = why_losing(NAME, api=api)
    assert "Only 12 days are followed. That says little about a cause." in found.text
    assert found.data["shares"]["market"] > 0.5


def test_dates_inside_the_follow_name_the_stretch(start, show, bars, api) -> None:
    bars.plant(10, 20, -0.01)
    start()
    show(25)
    found = why_losing(NAME, on(12), on(15), api=api)
    assert (found.data["from"], found.data["to"]) == (on(11), on(15))
    assert "This stretch was chosen" not in found.text
    gained = why_losing(NAME, on(1), on(5), api=api)
    assert gained.text.startswith(f'"{NAME}" gained 0.5% in these days.')


def test_a_doubt_about_the_run_and_a_changed_journal_line_are_repeated(
    start, show, bars, api, state
) -> None:
    bars.plant(5, 8, -0.01)
    start(
        "down = (df.close.shift(-1) < df.close).to_numpy()\n"
        'trades = [{"entry_i": i, "exit_i": i + 1} for i in range(1, len(df) - 1) if down[i]]'
    )
    show(20)
    rows = journal(state).read_bytes().split(b"\n")
    rows[3] = rows[3].replace(b'"at":"2', b'"at":"3', 1)
    journal(state).write_bytes(b"\n".join(rows))
    found = why_losing(NAME, api=api)
    assert "Look-ahead suspected in this run" in found.text
    assert "Line 4 of the follow journal" in found.text
    assert "1 day since the start is not in the journal yet" in found.text


def test_a_setup_lab_idea_is_read_too(bars, show, api) -> None:
    code = "def rule(df):\n    return pd.Series(np.isin(np.arange(len(df)), [30, 60, 90, 130]))"
    space: dict = {"pd": pd, "np": np}
    exec(code, space)
    setup_lab(bars.candles("BTC/USD", "1d"), space["rule"], symbol="BTC/USD", horizons=(1,))
    save_idea(NAME, run=read_rows()[-1]["run_index"], code=code, api=api)
    follow(NAME, hold=8, api=api)
    bars.plant(10, 20, -0.01)
    show(25)
    found = why_losing(NAME, api=api)
    assert "each match held for 8 bars" in found.text
    assert found.data["shares"]["market"] > 0


def test_what_cannot_be_answered_is_one_sentence(start, show, bars, api, state) -> None:
    def told(reading: object) -> str:
        assert reading.data == {} and "\n" not in reading.text
        return reading.text

    assert told(why_losing(NAME, api=api)).startswith("No idea is followed yet")
    start()
    assert told(why_losing(NAME, api=api)) == (
        f'"{NAME}" is followed since {on(0)}, and no day is completed since.'
    )
    show(5)
    ledger, kept = ledger_path().read_bytes(), journal(state).read_bytes()
    assert told(why_losing("Other", api=api)) == (
        f'There is no followed idea "Other"; the ideas followed now: "{NAME}".'
    )
    assert told(why_losing(f"  {NAME} ", api=api)) == (
        f'On the newest bars "{NAME}" never closed below an earlier high since {on(0)}, and its '
        "paper return so far is +0.50%."
    )
    earlier = f"This idea is followed since {on(0)}. For earlier days ask about run 1."
    assert told(why_losing(NAME, on(-9), on(3), api=api)) == earlier
    assert told(why_losing(NAME, end=on(-1), api=api)) == earlier
    assert told(why_losing(NAME, "spring", api=api)).startswith("Write each day as YYYY-MM-DD")
    bars.shown = 0
    assert told(why_losing(NAME, api=api)).startswith(f'"{NAME}" cannot be run again now: ')
    assert (ledger_path().read_bytes(), journal(state).read_bytes()) == (ledger, kept)


def test_an_idea_that_trades_nothing_has_no_loss(start, show, api) -> None:
    start("trades = []")
    show(3)
    assert why_losing(NAME, api=api).text.endswith("paper return so far is +0.00%.")


def test_it_loads_no_broker_code() -> None:
    code = (
        "import sys, alpha_terminal.why_losing\n"
        "print([m for m in sys.modules if 'broker' in m.lower() or 'brueconnect' in m.lower()])"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


def test_a_followed_idea_named_with_digits_comes_before_the_run(start, show, api) -> None:
    start("trades = []", name="2")
    show(3)
    # There is no run 2, so only the followed idea can give this answer.
    assert why_losing("2", api=api).text.startswith('On the newest bars "2" never closed below')
