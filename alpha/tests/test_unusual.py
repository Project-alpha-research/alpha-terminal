"""Unusual-now: the lab program with a small stand-in for STUMPY, then words, tables and order.

The stand-in is the left matrix profile written out in numpy, so a check without the lab still
catches a change in our own settings; where the lab is installed the real engine must agree with it.
"""

from __future__ import annotations

import importlib.util
import math
import subprocess
import sys
from datetime import UTC, date, datetime
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine import looks
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.runs_table import runs_frame
from alpha_terminal.lab import LAB_FOLDER, lab_installed, run_lab
from alpha_terminal.launcher import build_app
from alpha_terminal.markets.bars import CleanBars, Pacer, build_panel
from alpha_terminal.markets.universe import Market
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.research.reading import ResearchError
from alpha_terminal.setup_lab import load as load_module
from alpha_terminal.shapes import unusual, unusual_now, unusual_tables
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient
from lse_terminal.providers import userdata


def fake_lab(program: str, payload: dict, timeout: float) -> dict:
    assert program == "novelty"
    return {
        s: {"reason": "too few bars"}
        if len(b["close"]) < 100
        else {"percentile": float(b["close"][-1] % 100), "likeness": 0.5, "score": 1.0}
        for s, b in payload["markets"].items()
    }


@pytest.fixture(autouse=True)
def stand_in(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(unusual, "run_lab", fake_lab)


def _stump(close: np.ndarray, window: int, T_A_subseq_isconstant: np.ndarray) -> SimpleNamespace:
    """For each stretch, the most alike one that starts before its excluded neighbours."""
    zone = math.ceil(window / sys.modules["stumpy"].config.STUMPY_EXCL_ZONE_DENOM)
    view = np.lib.stride_tricks.sliding_window_view(close, window)
    rows = (view - view.mean(axis=1, keepdims=True)) / view.std(axis=1, keepdims=True)
    alike = rows @ rows.T
    left = [int(np.argmax(alike[i, : i - zone])) if i > zone else -1 for i in range(len(rows))]
    return SimpleNamespace(left_I_=np.array(left))


@pytest.fixture
def novelty(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The lab program itself, loaded here with the stand-in."""
    fake = ModuleType("stumpy")
    fake.config, fake.stump = SimpleNamespace(STUMPY_EXCL_ZONE_DENOM=4), _stump
    monkeypatch.setitem(sys.modules, "stumpy", fake)
    monkeypatch.syspath_prepend(LAB_FOLDER)
    spec = importlib.util.spec_from_file_location("lab_novelty", LAB_FOLDER / "novelty.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _question(frame: pd.DataFrame) -> dict:
    ts, close = frame["ts"].to_numpy(float), frame["close"].to_numpy(float)
    spike, usual, flat = close.copy(), close.copy(), close.copy()
    spike[-20:] = spike[-21] * np.where(np.arange(20) % 2, 1.2, 0.8)
    usual[200:220] = 50 + usual[-20:] / 2
    flat[-20:] = 5.0
    markets = {"spike": spike, "usual": usual, "walk": close, "flat": flat, "short": close[:50]}
    given = {name: {"ts": ts[: len(c)], "close": c} for name, c in markets.items()}
    return {"window": 20, "markets": given}


def test_a_shape_never_seen_before_scores_above_a_usual_one(
    walk400: pd.DataFrame, novelty: ModuleType
) -> None:
    found = novelty.main(_question(walk400))
    assert found["spike"]["percentile"] == 100.0  # its own bars a few days ago do not count
    assert found["usual"]["percentile"] == 0.0
    assert found["usual"]["likeness"] == pytest.approx(1.0)


def test_a_market_that_cannot_be_scored_says_why_in_plain_words(
    walk400: pd.DataFrame, novelty: ModuleType
) -> None:
    question = _question(walk400)
    question["markets"]["holed"] = {**question["markets"]["walk"], "close": np.full(400, np.nan)}
    found = novelty.main(question)
    assert found["short"]["reason"] == "has 50 daily bars and needs 121"
    assert found["flat"]["reason"] == "its last 20 closes are all the same"
    assert found["holed"]["reason"] == "its bars hold a price or a date that cannot be used"


def test_later_bars_do_not_change_the_score_of_an_earlier_day(
    walk400: pd.DataFrame, novelty: ModuleType
) -> None:
    close, ts = walk400["close"].to_numpy(float), walk400["ts"].to_numpy(float)
    every = novelty.novelty_score(novelty.OHLCV(ts, *[close] * 4, close * 0), 20, as_of=ts[-1])
    cut = novelty.main({"window": 20, "markets": {"X": {"ts": ts[:301], "close": close[:301]}}})
    assert cut["X"]["score"] == pytest.approx(every.scores[301 - 20])


@pytest.mark.skipif(not lab_installed(), reason="the lab is not installed here")
def test_the_real_engine_agrees_with_the_stand_in(
    walk400: pd.DataFrame, novelty: ModuleType
) -> None:
    question = _question(walk400)
    real, here = run_lab("novelty", question, 120), novelty.main(question)
    assert real.keys() == here.keys()
    for name in here:
        assert real[name] == pytest.approx(here[name])


def _library(frames: dict[str, pd.DataFrame]) -> dict[Market, CleanBars]:
    known = {}
    for symbol, frame in frames.items():
        wide = frame.drop(columns="ts")
        wide.index = pd.to_datetime(frame["ts"], unit="s")
        known[Market(symbol, "stock")] = CleanBars(wide, 0, {})
    refresh(TerminalApi(), list(known), Pacer(), today=date(2026, 12, 9), known=known)
    return known


def test_unusual_now_puts_the_most_unusual_first_and_names_the_rest(walk400: pd.DataFrame) -> None:
    _library({"A": walk400, "B": walk400.iloc[:-30], "C": walk400.iloc[:50]})
    reading = unusual_now(symbols=["A", "B", "C", "D"])
    shares = [row["percentile"] for row in reading.data["rows"]]
    assert shares == sorted(shares, reverse=True) and len(shares) == 2
    assert reading.data["left_out"] == {"C": "too few bars", "D": "not in the bars library"}
    assert "C (too few bars)" in str(reading)
    (row,) = read_rows()
    assert (row["kind"], row["variants"]) == ("unusual", 0)
    frame = runs_frame([row])
    assert frame["k_unusual"].tolist() == [1.0] and frame["kind"].isna().all()


def test_a_recorded_look_asks_home_for_the_new_runs_table(
    walk400: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    _library({"A": walk400})
    asked = []
    monkeypatch.setattr(looks, "refresh_in_background", lambda: asked.append(len(read_rows())))
    text = str(unusual_now(symbols=["A"]))
    assert asked == [1]  # once, when the row is in the ledger
    assert "Recorded as run 1, not counted as a try." in text


def test_the_closes_of_a_file_join_those_of_the_library_before_the_scores(
    walk400: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = TestClient(build_app(), base_url="http://127.0.0.1")
    monkeypatch.setattr(load_module, "TerminalApi", lambda: TerminalApi(client=client))
    own = walk400.round(2)  # My Data keeps five decimals
    userdata.import_csv("RIVER", own.rename(columns={"ts": "time"}).to_csv(index=False))
    _library({"RIVER": walk400 * [1, 2, 2, 2, 2, 1], "A": walk400})
    sent: list[dict] = []

    def lab(program: str, payload: dict, timeout: float) -> dict:
        sent.append({name: one["close"].tolist() for name, one in payload["markets"].items()})
        return fake_lab(program, payload, timeout)

    monkeypatch.setattr(unusual, "run_lab", lab)
    text = str(unusual_now(symbols=["RIVER", "A"], my_data=["RIVER"]))
    assert sent == [{"RIVER": own["close"].tolist(), "A": walk400["close"].tolist()}]
    assert "Data: My Data file 'RIVER', a local file and not LSE market data." in text
    unusual_now(symbols=["RIVER", "A"])
    named, plain = read_rows()
    assert named["data_source"].startswith("My Data file 'RIVER'") and "data_source" not in plain
    assert "symbols=" in str(unusual_now(my_data=True))
    assert "my_data names B" in str(unusual_now(symbols=["A"], my_data="B"))


def test_with_equal_percentiles_the_least_alike_market_is_first(
    walk400: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    alike = {"A": 0.9, "B": 0.4, "C": 0.7}
    answer = {s: {"percentile": 80.0, "likeness": v, "score": 1.0} for s, v in alike.items()}
    monkeypatch.setattr(unusual, "run_lab", lambda *_: answer)
    _library(dict.fromkeys(alike, walk400))
    assert [r["symbol"] for r in unusual_now(symbols=list(alike)).data["rows"]] == ["B", "C", "A"]


def test_an_impossible_window_is_a_plain_sentence() -> None:
    for window in (4, 20.5, "20"):
        with pytest.raises(ResearchError, match="^window must be a whole number of 5 or more, not"):
            unusual_now(window, symbols=["A"])
    assert read_rows() == []


def test_the_scan_tables_hold_each_market_on_its_own_last_day(walk400: pd.DataFrame) -> None:
    panel = build_panel(_library({"A": walk400, "B": walk400.iloc[:-30]}))
    tables = unusual_tables(panel, {})
    assert set(tables) == {"alpha_unusual_pct", "alpha_unusual_like"}
    frame = tables["alpha_unusual_pct"]
    last = {s: datetime.fromtimestamp(t, UTC).date() for s, t in
            {"A": walk400["ts"].iloc[-1], "B": walk400["ts"].iloc[-31]}.items()}  # fmt: skip
    for symbol, day in last.items():
        column = frame[symbol].dropna()
        assert [d.date() for d in column.index] == [day]
        assert column.iloc[0] == pytest.approx(panel.series("close", symbol).iloc[-1] % 100)
    assert read_rows() == []


def test_the_terminal_never_imports_an_engine() -> None:
    code = (
        "import sys, alpha_terminal.shapes\nprint(sorted({'stumpy', 'numba'} & set(sys.modules)))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"
