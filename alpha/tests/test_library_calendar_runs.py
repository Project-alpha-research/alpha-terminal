"""The calendar ideas as the owner asks for them: their separate episodes, and their trades on bars
of LSE that hold a day on which the exchange was closed."""

from __future__ import annotations

import tomllib
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import alpha_terminal.setup_lab.load as load_module
import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal import sweep as sweep_module
from alpha_terminal.engine import clean
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.run_store import load_result
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.ideas.find import run_idea
from alpha_terminal.ideas.library import PUBLISHED_DIR, load_records
from alpha_terminal.research.us_calendar import sessions
from alpha_terminal.setup_lab import load_bars, setup_lab
from alpha_terminal.terminal_api import TerminalApi


@pytest.fixture(autouse=True)
def _state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))


def made_up(last: str) -> pd.DataFrame:
    days = sessions("2024-01-02", last)
    close = 100 * np.exp(np.cumsum(np.random.default_rng(2).normal(0, 0.01, len(days))))
    open_ = np.r_[100.0, close[:-1]]
    frame = pd.DataFrame({"ts": days.as_unit("s").asi8, "open": open_})
    return frame.assign(
        high=np.maximum(open_, close), low=np.minimum(open_, close), close=close, volume=1.0
    )


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Starts a terminal with these bars; its backtest route runs the real engine."""

    def start(bars: pd.DataFrame, instruments: list[dict]) -> None:
        def answer(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/instruments":
                return httpx.Response(200, json=instruments)
            return httpx.Response(200, json={"candles": bars.to_numpy().tolist()})

        def fake() -> TerminalApi:
            client = httpx.Client(
                transport=httpx.MockTransport(answer), base_url="http://127.0.0.1"
            )
            return TerminalApi(client=client)

        def post(path: str, body: dict, *, timeout: float | None = None) -> dict:
            run = AlphaEngine().run(
                body["script"], bars.copy(), body["symbol"], "1d", body["options"]
            )
            return {"stats": run.stats}

        monkeypatch.setattr(load_module, "TerminalApi", fake)
        sweeper = SimpleNamespace(post=post, close=lambda: None)
        monkeypatch.setattr(sweep_module, "TerminalApi", lambda url: sweeper)
        monkeypatch.setattr(sweep_module, "Pacer", lambda: SimpleNamespace(wait=lambda: None))

    return start


@pytest.fixture
def terminal(serve: Callable[..., None]) -> None:
    """Fourteen made-up months of a market whose class is not known."""
    serve(made_up("2025-02-28"), [])


def test_the_library_holds_these_eight_calendar_ideas() -> None:
    held = {r.id for r in load_records() if r.run is not None and r.run.family == "calendar"}
    assert held >= {
        "turn-of-the-month",
        "halloween-effect",
        "month-end-bonds",
        "monday",
        "before-a-holiday",
        "option-expiry-week",
        "same-month-market",
        "bitcoin-weekend",
    }


def test_a_setup_says_how_many_episodes_it_has(terminal: None) -> None:
    text = run_idea("turn-of-the-month", symbol="SPY")
    # The session before the last one of each month, from January 2024 to February 2025.
    assert text.count("14 separate episodes, from 2024-01-30 to 2025-02-27") == 1
    assert len(read_rows()) == 1
    assert len(text) < 3000


def test_a_script_says_how_many_trades_it_made(terminal: None) -> None:
    text = run_idea("option-expiry-week", symbol="SPY")
    (row,) = read_rows()
    trades = load_result(row["result_sha256"])["trades"]
    assert len(trades) == 14
    # The weeks of 19 January 2024 and 21 February 2025; Presidents' Day is a Monday, so the last
    # week starts on Tuesday the 18th. Both are left on the first session of the next week.
    assert "14 separate episodes, from 2024-01-16 to 2025-02-24." in text


def test_two_markets_have_a_line_each(terminal: None) -> None:
    text = run_idea("halloween-effect")
    for symbol in ("SPY", "EFA"):
        said = f"{symbol}: 2 separate episodes, from 2024-01-03 to 2025-02-28."
        assert text.count(said) == 1


def test_a_setup_on_two_markets_has_a_line_each(terminal: None) -> None:
    text = run_idea("turn-of-the-month", symbol=["SPY", "QQQ"])
    for symbol in ("SPY", "QQQ"):
        said = "14 separate episodes, from 2024-01-30 to 2025-02-27, in 2 different years."
        assert text.count(f"{symbol}: {said}") == 1


def test_many_markets_keep_the_text_short_enough_to_quote(terminal: None) -> None:
    text = run_idea("halloween-effect", symbol=[f"MARKET{i}" for i in range(40)])
    assert len(text) < 3000
    assert "lines of the result were cut." in text


def test_another_family_has_no_such_line(terminal: None) -> None:
    text = run_idea("high-volume-premium", symbol="SPY")
    assert "Setup Lab: SPY" in text
    assert "separate episode" not in text


@pytest.mark.parametrize(
    ("name", "found_later"),
    [
        ("turn-of-the-month", "McConnell and Xu (2008, Financial Analysts Journal 64(2)"),
        ("halloween-effect", "Andrade, Chhaochharia and Fuerst (2013, Financial Analysts Journal"),
    ],
)
def test_the_code_joined_the_record_and_left_its_words(name: str, found_later: str) -> None:
    record = tomllib.loads((PUBLISHED_DIR / f"{name}.toml").read_text(encoding="utf-8"))
    assert record["decay_evidence"].startswith(found_later)
    assert list(record)[-1] == "run"


# --- a thin bar on a day the exchange was closed --------------------------------------------------

THIN = ["2024-03-29", "2024-11-28", "2025-09-01"]  # Good Friday, Thanksgiving, Labor Day


def with_thin_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """The bars and one more on each closed day, at the close before it, as LSE sends them."""
    thin = pd.DataFrame({"ts": pd.DatetimeIndex(THIN).as_unit("s").asi8})
    before = bars["close"].to_numpy()[np.searchsorted(bars["ts"], thin["ts"]) - 1]
    thin = thin.assign(open=before, high=before, low=before, close=before, volume=1.0)
    return pd.concat([bars, thin]).sort_values("ts", ignore_index=True)


def day(ts: float) -> str:
    return f"{pd.Timestamp(ts, unit='s'):%Y-%m-%d}"


def script_trades(name: str) -> list[tuple[str, str]]:
    run_idea(name, symbol="SPY")
    found = load_result(read_rows()[-1]["result_sha256"])["trades"]
    return [(day(t["entry_ts"]), day(t["exit_ts"])) for t in found]


def rule_of(name: str) -> tuple[Callable[[pd.DataFrame], pd.Series], int]:
    """The rule of a setup of the library, and the bars it holds."""
    (run,) = [record.run for record in load_records() if record.id == name]
    space: dict = {"pd": pd, "np": np}
    exec(compile(run.code, name, "exec"), space)
    return space["rule"], run.horizon


def setup_trades(name: str) -> list[tuple[str, str]]:
    """Each separate match from the open of the next bar to the close of the last one held."""
    rule, hold = rule_of(name)
    bars = load_bars("SPY")
    matches = setup_lab(bars, rule, symbol="SPY", horizons=[hold]).data
    ts = [day(t) for t in bars["ts"]]
    ends = [(p + 1, p + hold) for p in matches["match_bars"] if p + hold < len(ts)]
    return [(ts[first], ts[last]) for first, last in ends]


@pytest.mark.parametrize(
    ("name", "trades_of", "right"),
    [
        ("before-a-holiday", script_trades, ("2024-11-27", "2024-11-29")),
        ("turn-of-the-month", setup_trades, ("2024-11-29", "2024-12-04")),
        ("month-end-bonds", setup_trades, ("2024-11-26", "2024-11-29")),
        ("monday", script_trades, ("2024-04-01", "2024-04-02")),
    ],
)
def test_a_bar_on_a_closed_day_moves_no_trade(
    serve: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    trades_of: Callable[[str], list[tuple[str, str]]],
    right: tuple[str, str],
) -> None:
    monkeypatch.setattr(clean, "lookup", lambda _symbol: "etf")
    etf = [{"symbol": "SPY", "category": "ETFs"}]
    bars = made_up("2026-02-27")
    serve(with_thin_bars(bars), etf)
    found = trades_of(name)
    assert right in found
    serve(bars, etf)
    assert found == trades_of(name)


def test_the_turn_of_the_month_marks_one_bar_before_each_month_end(
    serve: Callable[..., None],
) -> None:
    serve(with_thin_bars(made_up("2026-02-27")), [{"symbol": "SPY", "category": "ETFs"}])
    bars = load_bars("SPY")
    assert "Dropped 3 bars on a day the exchange was closed." in bars.attrs["note"]
    marked = [day(ts)[:7] for ts in bars["ts"][rule_of("turn-of-the-month")[0](bars)]]
    assert marked == [f"{month:%Y-%m}" for month in pd.period_range("2024-01", "2026-02", freq="M")]
    text = run_idea("turn-of-the-month", symbol="SPY")
    said = "26 separate episodes, from 2024-01-30 to 2026-02-26, in 3 different years."
    assert said in text
