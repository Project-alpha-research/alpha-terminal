"""Every library record that can run, on made-up bars: it answers, and later bars change nothing.

One parametrised test over all files, so a new record is tested the day it is added. The records
are read as plain TOML: what is tested is the code as it stands in the file, run as the product
runs it, with the new names of modules that moved.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine.moved_names import with_new_names
from alpha_terminal.ideas import steps
from alpha_terminal.ideas.library import LIBRARY_DIR
from alpha_terminal.research import bars_store

BARS = 2600
CUTS = (700, 1333, 1900, 2222, 2480, 2590)
# So rare that a random walk may hold none; their own tests draw one by hand.
RARE = {"high-tight-flag", "jump-on-heavy-volume"}


def _runs() -> dict[str, dict]:
    found = {}
    for path in sorted(LIBRARY_DIR.rglob("*.toml")):
        record = tomllib.loads(path.read_text(encoding="utf-8"))
        if "run" in record:
            found[record["id"]] = record["run"]
    return found


RUNS = _runs()


def made_up(seed: int, freq: str = "B") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, BARS)))
    open_ = np.r_[100.0, close[:-1]] * np.exp(rng.normal(0, 0.004, BARS))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.006, BARS)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.006, BARS)))
    days = pd.date_range("2015-01-01", periods=BARS, freq=freq)
    prices = {"open": open_, "high": high, "low": low, "close": close}
    volume = rng.lognormal(10, 0.6, BARS)
    return pd.DataFrame({"ts": days.as_unit("s").asi8, **prices, "volume": volume})


def _outside_file(folder: Path, name: str, values: np.ndarray, days: pd.DatetimeIndex) -> None:
    """A made-up FRED file in the form `context.sources` reads: each value known a day later."""
    folder.mkdir(parents=True, exist_ok=True)
    known = days + pd.Timedelta(days=1)
    table = pd.DataFrame({"obs_date": days.date, "value": values, "known_from": known.date})
    path = folder / f"{name}.parquet"
    table.assign(series_id=name, known_until=None).to_parquet(path, index=False)
    told = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    path.with_suffix(".json").write_text(json.dumps(told))


@pytest.fixture(autouse=True)
def _other_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """What some records read beside their own bars: a second market, sector funds, the VIX."""
    monkeypatch.setenv("ALPHA_DATA_DIR", str(tmp_path / "data"))
    days = pd.date_range("2014-12-01", periods=BARS + 60, freq="B")
    steps_of_fear = np.random.default_rng(9).normal(0, 1.8, len(days))
    fear = 20 + np.abs(np.cumsum(steps_of_fear)) % 25
    _outside_file(tmp_path / "data" / "main" / "context" / "fred", "VIXCLS", fear, days)
    monkeypatch.setattr(steps, "stored_bars", lambda symbol: made_up(77))
    funds = made_up(78)
    index = pd.to_datetime(funds["ts"], unit="s")
    held = SimpleNamespace(close=pd.DataFrame({"XLK": funds["close"].to_numpy()}, index=index))
    monkeypatch.setattr(bars_store, "load_panel", lambda **asked: held)


def _names(run: dict) -> dict:
    space = {"pd": pd, "np": np}
    exec(compile(with_new_names(run["code"]), "<record>", "exec"), space)
    return space


def _trades(code: str, df: pd.DataFrame) -> list[dict]:
    space = {"df": df.copy(), "params": {}}
    exec(compile(with_new_names(code), "<record>", "exec"), space)
    return space["trades"]


def _of(run_with: str) -> list[str]:
    return [name for name, run in RUNS.items() if run["run_with"] == run_with]


@pytest.mark.parametrize("name", _of("setup_lab"))
def test_a_rule_answers_each_bar_and_keeps_its_answers(name: str) -> None:
    run, df = RUNS[name], made_up(5)
    rule, seen = _names(run)["rule"], False
    for version in run.get("versions", [None]):

        def answers(bars: pd.DataFrame, given: object = version) -> np.ndarray:
            return np.asarray(rule(bars.copy()) if given is None else rule(bars.copy(), given))

        whole = answers(df)
        assert whole.shape == (BARS,) and whole.dtype == bool
        seen |= bool(whole.any())
        for cut in CUTS:
            assert np.array_equal(answers(df.iloc[:cut].reset_index(drop=True)), whole[:cut])
    assert seen or name in RARE


@pytest.mark.parametrize("name", _of("sweep"))
def test_a_script_trades_and_keeps_its_closed_trades(name: str) -> None:
    code = RUNS[name]["code"]
    df = made_up(5, "D" if "BTC/USD" in RUNS[name]["markets"] else "B")
    whole = _trades(code, df)
    assert whole and all(0 < t["entry_i"] < t["exit_i"] < BARS for t in whole)
    for cut in CUTS:
        part = _trades(code, df.iloc[:cut].reset_index(drop=True))
        closed = [[t for t in trades if t["exit_i"] < cut - 1] for trades in (part, whole)]
        assert closed[0] == closed[1]


@pytest.mark.parametrize("name", _of("panel_test"))
def test_a_factor_ranks_and_keeps_its_values(name: str) -> None:
    markets = {f"S{i}": made_up(100 + i) for i in range(12)}
    index = pd.to_datetime(markets["S0"]["ts"], unit="s")

    def panel(upto: int) -> SimpleNamespace:
        columns = ("open", "high", "low", "close", "volume")
        frames = {
            c: pd.DataFrame({s: df[c].to_numpy() for s, df in markets.items()}, index=index)
            for c in columns
        }
        # Most stocks lack a few of the panel's days.
        for frame in frames.values():
            frame.iloc[2300:2318, 3] = np.nan
        return SimpleNamespace(**{c: frame.iloc[:upto] for c, frame in frames.items()})

    factor = _names(RUNS[name])["factor"]
    whole = factor(panel(BARS))
    assert whole.shape == (BARS, 12)
    assert np.isfinite(whole.iloc[-1].to_numpy(float)).sum() >= 3
    for cut in CUTS:
        before = whole.iloc[:cut].to_numpy(float)
        after = factor(panel(cut)).to_numpy(float)
        assert np.allclose(before, after, rtol=1e-9, atol=0.0, equal_nan=True)
