"""The research agent on the coin table with the coins that left. Made up: no model, no worker."""

from __future__ import annotations

import importlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.alpha_panel import load_tools
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.home.universe import Market
from alpha_terminal.local_data import LocalDataError
from alpha_terminal.research import (
    agent,
    agent_judge,
    agent_markets,
    bars_store,
    panel_stats,
)
from alpha_terminal.research import agent_files as files
from alpha_terminal.research.crypto_wide import LEFT, MERGED_WORD, TRADING, Coin, WidePanel
from alpha_terminal.research.panel_test import panel_test

WORKER = Path(__file__).resolve().parents[1] / "workers" / "rdagent"
DAYS = pd.date_range("2020-01-01", periods=400)
NAMES = [f"C{n:02}" for n in range(30)]
CODE = "the code of the factor"
SURVIVORS = "Stock lists hold survivors only."


def table(count: int = len(DAYS), seed: int = 8) -> WidePanel:
    """30 coins, 6 of which end before the last day after a fall; a longer one begins the same."""
    days = pd.date_range(DAYS[0], periods=count)
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, (900, 30)), axis=0))[:count]
    close = pd.DataFrame(close, index=days, columns=NAMES)
    coins = {}
    for n, name in enumerate(NAMES):
        last, state = days[-1], TRADING
        if n < 6:
            last, state = DAYS[200 + 20 * n], MERGED_WORD if n == 5 else LEFT
            close.loc[last - pd.Timedelta(days=2) : last, name] *= 0.1
            close.loc[last + pd.Timedelta(days=1) :, name] = np.nan
        coins[name] = Coin(days[0], last, state, ("OLD",) if n == 7 else ())
    frames = dict.fromkeys(("open", "high", "low", "close"), close)
    markets = tuple(Market(name, "crypto") for name in NAMES)
    volume = close * 0 + rng.uniform(1, 100, 30)
    return WidePanel(**frames, volume=volume, markets=markets, missing=(), short=(), coins=coins)


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))


def frozen(monkeypatch: pytest.MonkeyPatch, panel: WidePanel, horizon: int = 7) -> Path:
    monkeypatch.setattr(agent_judge, "wide_panel", lambda: panel)
    asked = {"theme": "calm coins", "asset_class": "crypto-wide", "horizon": horizon}
    job = files.new_job({**asked, "runs": 1, "rounds": 1})
    agent_judge.freeze(job)
    return job


def judged(job: Path, values: pd.DataFrame, name: str = "calm") -> dict:
    folder = job / "factors" / name
    files.write_json(folder / "request.json", {"name": name, "lookahead": [5, 0, 0], "unsure": 0})
    (folder / "factor.py").write_text(CODE)
    values.to_parquet(folder / "values.parquet")
    assert agent_judge.main(["judge", str(job), name]) == 0
    return json.loads((folder / "reading.json").read_text())


def frames_of(job: Path) -> dict[str, pd.DataFrame]:
    return {name: pd.read_parquet(job / "panel" / f"{name}.parquet") for name in agent_judge.FIELDS}


def momentum(panel: object) -> pd.DataFrame:
    return panel.close.pct_change(20, fill_method=None)


def figures(readings: dict) -> dict:
    """The readings without the clock and the number of the run."""
    return {k: v for k, v in readings.items() if k not in ("alphaPanelSeconds", "alphaRunId")}


def test_a_factor_of_the_job_reads_as_the_panel_test_does(monkeypatch) -> None:
    panel = table()
    reading = judged(frozen(monkeypatch, panel), momentum(panel))
    direct = panel_test(
        momentum(panel),
        name="calm",
        horizon=7,
        asset_class="crypto-wide",
        panel=panel,
        source=CODE,
        lookahead=(5, 0, 0),
    )
    # Through JSON, as the job's answer went.
    assert figures(reading["readings"]) == figures(json.loads(json.dumps(direct["readings"])))
    first, second = read_rows()
    assert (first["market"], first["variants"]) == ("PANEL:crypto-wide|1d", 4)
    assert first["look_key"] == second["look_key"]


def test_the_job_keeps_the_table_it_began_with(monkeypatch) -> None:
    panel = table()
    values = momentum(panel)
    one = judged(frozen(monkeypatch, panel), values)
    job = frozen(monkeypatch, panel)
    monkeypatch.setattr(agent_judge, "wide_panel", lambda: table(seed=99))
    agent_judge.freeze(job)  # a restart comes here again
    other = judged(job, values)
    assert figures(other["readings"]) == figures(one["readings"])
    again = agent_markets.coin_panel_of(job, frames_of(job))
    assert dict(again.coins) == dict(panel.coins)


def test_a_coin_that_left_keeps_its_last_return(monkeypatch) -> None:
    panel = table()
    values = momentum(panel)
    # The same coins without their last three days, the days of the fall.
    cut = {}
    for name in agent_judge.FIELDS:
        frame = getattr(panel, name).copy()
        for coin in NAMES[:6]:
            frame.loc[panel.coins[coin].last - pd.Timedelta(days=2) :, coin] = np.nan
        cut[name] = frame
    before = pd.Timedelta(days=3)
    ends = {
        name: replace(coin, last=coin.last - before) if coin.state != TRADING else coin
        for name, coin in panel.coins.items()
    }
    whole = judged(frozen(monkeypatch, panel), values)["readings"]
    less = judged(frozen(monkeypatch, replace(panel, **cut, coins=ends)), values)["readings"]
    assert whole["alphaPanelAllMeanPct"] < less["alphaPanelAllMeanPct"]


def test_later_bars_change_no_earlier_period(monkeypatch) -> None:
    found = []
    for count in (360, 500):  # after the last of the six ends
        job = frozen(monkeypatch, table(count))
        panel = agent_markets.coin_panel_of(job, frames_of(job))
        values = momentum(panel)
        fwd = panel_stats.forward_returns(panel.open, 7, panel.close)
        rows = panel_stats.rebalance_rows(values, 7)
        found.append(panel_stats.period_table(values, fwd, rows)[0])
    assert len(found[1]) > len(found[0]) > 30
    pd.testing.assert_frame_equal(found[1].iloc[: len(found[0])], found[0])


def test_the_report_of_a_coin_job_speaks_of_the_coins(monkeypatch) -> None:
    panel = table()
    job = frozen(monkeypatch, panel)
    judged(job, momentum(panel))
    entry = {"round": 1, "hypothesis": "h", "why": "w", "names": ["calm"], "factors": ["calm"]}
    entry |= {"observations": "o", "next_idea": "n", "built_on": False}
    files.write_json(job / "rounds" / "0001.json", entry)
    files.write_json(job / "state.json", {"state": "finished", "run": 1, "reason": "done"})
    said = (
        "30 coins, 5 of them left Binance.",
        "Only pairs that began on Binance by August 2020; coins born later are missing.",
        "Each recorded factor counted as 4 tries.",
        "Commission 0.10% a side.",
    )
    texts = [agent.status()]
    if hasattr(agent, "best"):  # the order agent-best may land after this one
        texts.append(agent.best())
    for text in texts:
        assert "survivors" not in text
        assert all(sentence in text for sentence in said)
        assert len(text) < 3000
    page = (job / "report.md").read_text()
    assert "Still trade" in page and "Total loss" in page
    assert "survivors" not in page
    [row] = read_rows()
    assert f"counted as {row['variants']} tries" in page


def test_a_coin_job_without_its_table_yet_does_not_speak_of_survivors() -> None:
    asked = {"theme": "calm", "asset_class": "crypto-wide", "horizon": 7, "runs": 1, "rounds": 1}
    text = agent.short_text(files.new_job(asked))
    assert "survivors" not in text
    assert "Commission 0.10% a side. Each recorded factor counted as 4 tries.\n" in text


def test_a_stock_job_is_as_it_was(monkeypatch) -> None:
    panel = bars_store.ResearchPanel(
        **{name: getattr(table(), name) for name in agent_judge.FIELDS},
        markets=(),
        missing=(),
        short=(),
    )
    monkeypatch.setattr(agent_judge, "load_panel", lambda asset_class: panel)
    asked = {"theme": "calm", "asset_class": "stock", "horizon": 5, "runs": 1, "rounds": 1}
    job = files.new_job(asked)
    agent_judge.freeze(job)
    assert sorted(path.name for path in (job / "panel").iterdir()) == sorted(
        f"{name}.parquet" for name in agent_judge.FIELDS
    )
    assert "tries" not in judged(job, momentum(panel))["text"].split("Counted as")[1][:12]
    assert (
        "Panel readings, not tests of a tradable strategy: no order fills were simulated. "
        "Commission 0.10% a side. Stock lists hold survivors only. Each recorded factor "
        "counted as one try.\n" in agent.short_text(job)
    )


@pytest.fixture
def desk(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    launched: list[Path] = []
    monkeypatch.setattr(files, "worker_python", lambda: Path(sys.executable))
    monkeypatch.setattr(agent, "_launch", launched.append)
    route = {"model": "m", "price_in": 1.0, "price_out": 1.0, "key_file": "/nowhere"}
    files.write_json(files.root() / "route.json", route)
    return launched


def test_an_unknown_class_is_refused_with_the_known_ones(monkeypatch, desk) -> None:
    daily = [{"symbol": "A", "asset_class": "stock"}, {"symbol": "B", "asset_class": "etf"}]
    monkeypatch.setattr(agent_markets, "index", lambda: daily)
    with pytest.raises(agent.AgentError, match="Use one of: crypto-wide, etf, stock"):
        agent.start("calm", asset_class="bonds")
    assert files.latest_job() is None and desk == []
    assert agent.start("calm", asset_class="crypto-wide", horizon=7).startswith("Started.")
    assert files.read_json(files.latest_job() / "job.json")["asset_class"] == "crypto-wide"


def test_with_an_empty_library_the_job_itself_says_what_to_run(desk) -> None:
    assert agent.start("calm").startswith("Started.")


def test_missing_coin_files_are_one_sentence(monkeypatch, capsys) -> None:
    def away() -> WidePanel:
        raise LocalDataError("This computer has no crypto files in the data folder.")

    monkeypatch.setattr(agent_judge, "wide_panel", away)
    asked = {"theme": "calm", "asset_class": "crypto-wide", "horizon": 5}
    job = files.new_job({**asked, "runs": 1, "rounds": 1})
    assert agent_judge.main(["freeze", str(job)]) == 1
    assert capsys.readouterr().err == (
        "Error: This computer has no crypto files in the data folder.\n"
    )


def test_the_words_to_rd_agent_fit_the_markets(monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(WORKER))
    monkeypatch.delitem(sys.modules, "market_words", raising=False)
    words = importlib.import_module("market_words").market_words
    sys.modules.pop("market_words")
    assert words("stock") == words("etf") == SURVIVORS
    assert words("crypto-wide") == (
        "The table also holds coins that died or left the exchange; a coin that ends inside a "
        "holding time is sold at its last close. Trading never stops, also not at weekends."
    )


def test_the_panel_has_an_entry_for_coins() -> None:
    [tool] = [tool for tool in load_tools() if tool.id == "research-agent-coins"]
    assert "crypto-wide" in tool.prompt
