"""The ideas on fear, the Fed and recessions as the owner asks for them, with and without files."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import alpha_terminal.setup_lab.load as load_module
import httpx
import pandas as pd
import pytest
from alpha_terminal import sweep as sweep_module
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.home.bars import CleanBars, Pacer
from alpha_terminal.home.universe import Market
from alpha_terminal.ideas import library
from alpha_terminal.ideas.find import run_idea
from alpha_terminal.ideas.library import find_record
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.research.us_calendar import sessions
from alpha_terminal.terminal_api import TerminalApi
from lse_terminal.backtest.contract import BacktestError

# Each first day of a spike of the VIX: a rise of five points that stays.
SPIKES = ("2020-02-24", "2020-06-11", "2020-10-28", "2022-01-24")


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("ALPHA_DATA_DIR", str(tmp_path / "data"))
    return tmp_path / "state"


def flat(first: str = "2019-01-02", last: str = "2022-12-30") -> pd.DataFrame:
    days = sessions(first, last)
    frame = pd.DataFrame({"ts": days.as_unit("s").asi8})
    return frame.assign(open=100.0, high=101.0, low=99.0, close=100.0, volume=1.0)


@pytest.fixture
def terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """A terminal with flat bars; its backtest route runs the real engine and keeps its errors."""

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/instruments":
            return httpx.Response(200, json=[])
        return httpx.Response(200, json={"candles": flat().to_numpy().tolist()})

    def fake() -> TerminalApi:
        client = httpx.Client(transport=httpx.MockTransport(answer), base_url="http://127.0.0.1")
        return TerminalApi(client=client)

    def post(path: str, body: dict, *, timeout: float | None = None) -> dict:
        try:
            run = AlphaEngine().run(body["script"], flat(), body["symbol"], "1d", body["options"])
        except BacktestError as error:
            raise sweep_module.TerminalApiError(str(error), 400) from None
        return {"stats": run.stats}

    monkeypatch.setattr(load_module, "TerminalApi", fake)
    sweeper = SimpleNamespace(post=post, close=lambda: None)
    monkeypatch.setattr(sweep_module, "TerminalApi", lambda url: sweeper)
    monkeypatch.setattr(sweep_module, "Pacer", lambda: SimpleNamespace(wait=lambda: None))


def write_vix(tmp_path: Path, changes: dict[str, float] | None = None) -> None:
    """A VIX that rises by five points on each day of `SPIKES`; `changes` sets single days."""
    folder = tmp_path / "data" / "main" / "context" / "fred"
    folder.mkdir(parents=True, exist_ok=True)
    days = pd.bdate_range("2018-12-03", "2022-11-18")
    value = 14.0 + 5.0 * sum(((days >= day).astype(float) for day in SPIKES), start=0 * days.day)
    told = pd.Series(value, index=days)
    for day, level in (changes or {}).items():
        told[day] = level
    known = days + pd.Timedelta(days=1)
    table = {"obs_date": days.date, "value": told.to_numpy(), "known_from": known.date}
    path = folder / "VIXCLS.parquet"
    pd.DataFrame(table).to_parquet(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".json").write_text(json.dumps({"sha256": digest}))


def make_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record_id: str, old: str, new: str
) -> None:
    """An idea "made-up" on the shelf: a published one with one part of its code changed."""
    text = (library.PUBLISHED_DIR / f"{record_id}.toml").read_text(encoding="utf-8")
    assert old in text
    text = text.replace(f'id = "{record_id}"', 'id = "made-up"').replace(old, new)
    folder = tmp_path / "published"
    folder.mkdir()
    (folder / "made-up.toml").write_text(text, encoding="utf-8")
    monkeypatch.setattr(library, "PUBLISHED_DIR", folder)


def test_spikes_are_counted_with_their_years(terminal: None, tmp_path: Path) -> None:
    write_vix(tmp_path)
    text = run_idea("path-after-a-fear-spike", symbol="SPY")
    # The value of 24 February is known at the end of the 25th, so that bar is the match.
    said = "4 separate episodes, from 2020-02-25 to 2022-01-25, in 2 different years."
    assert text.count(said) == 1
    assert len(read_rows()) == 1
    assert len(text) < 3000


def test_the_result_says_where_the_outside_file_ends(terminal: None, tmp_path: Path) -> None:
    write_vix(tmp_path)
    text = run_idea("path-after-a-fear-spike", symbol="SPY")
    (line,) = [line for line in text.splitlines() if line.startswith("VIXCLS: VIX; on ")]
    # 18 November 2022 was a Friday; ten days later its value is too old.
    assert "bars, 2019-01-02 to 2022-11-28. " in line
    assert line.endswith(
        "The newest number is of 2022-11-18; 4 later bars repeat it and the last 23 bars have none."
    )


@pytest.mark.parametrize("name", ["VIXCLS", "VIX"])
def test_a_name_in_plain_text_also_says_where_the_file_ends(
    terminal: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    write_vix(tmp_path)
    old, new = 'known_on(df, ["VIXCLS"])["VIXCLS"]', f'known_on(df, "{name}")["{name}"]'
    make_up(tmp_path, monkeypatch, "path-after-a-fear-spike", old, new)
    text = run_idea("made-up", symbol="SPY")
    assert "4 separate episodes, " in text
    assert text.count(f"{name}: VIX; on 985 of 1008 bars, 2019-01-02 to 2022-11-28.") == 1


def test_a_later_value_changes_no_earlier_match(terminal: None, tmp_path: Path) -> None:
    seen = []
    for changes in ({}, {"2022-06-01": 90.0, "2022-11-18": 1.0}):
        write_vix(tmp_path, changes)
        space = {"pd": pd}
        exec(find_record("path-after-a-fear-spike").run.code, space)
        df = flat()
        marked = space["rule"](df)
        seen.append(df["ts"][marked & (df["ts"] < pd.Timestamp("2022-06-02").timestamp())].tolist())
    assert len(seen[0]) == 4
    assert seen[0] == seen[1]


def test_without_the_file_a_setup_is_one_plain_sentence(terminal: None, state: Path) -> None:
    text = run_idea("path-after-a-fear-spike", symbol="SPY")
    assert "VIXCLS" in text
    assert "\n" not in text
    assert "Traceback" not in text
    assert read_rows() == []
    assert not (state / "idea-runs.json").exists()


def test_the_weak_case_needs_no_file_and_says_so_first(terminal: None) -> None:
    text = run_idea("defensive-sectors-in-recession", symbol="XLP")
    weak = text.index("A known weak case, kept as an example.")
    assert weak < text.index(sweep_module.HEADER) < text.index("\nXLP | ")
    assert len(read_rows()) == 1
    # Said on 8 June 2020 and over on 19 July 2021: one stretch in these years.
    assert "1 separate episode, from 2020-06-09 to 2021-07-20." in text


def test_two_markets_name_their_bars_and_years_apart(terminal: None, tmp_path: Path) -> None:
    write_vix(tmp_path)
    text = run_idea("path-after-a-fear-spike", symbol=["SPY", "QQQ"])
    for symbol in ("SPY", "QQQ"):
        assert text.count(f"{symbol}: VIXCLS: VIX; on ") == 1
        assert text.count(f"{symbol}: 4 separate episodes, from ") == 1


def test_an_idea_that_reads_no_outside_data_names_none(terminal: None) -> None:
    assert "known" not in run_idea("turn-of-the-month", symbol="SPY").partition("Setup Lab: ")[2]


def test_without_the_file_a_script_passes_its_sentence_on(
    terminal: None, state: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old, new = 'known(df, ["recession"])["recession"] == 1', 'known(df, ["VIXCLS"])["VIXCLS"] > 1'
    make_up(tmp_path, monkeypatch, "defensive-sectors-in-recession", old, new)
    said = run_idea("made-up", symbol="XLP")
    assert "VIXCLS" in said
    assert "Traceback" not in said
    # The engine writes its usual error row, and that row is no try.
    assert [(row["error"] is not None, row["variants"]) for row in read_rows()] == [(True, 0)]
    assert not (state / "idea-runs.json").exists()


def test_without_the_file_a_list_of_markets_is_a_plain_sentence(
    terminal: None, state: Path
) -> None:
    text = run_idea("path-after-a-fear-spike", symbol=["SPY", "QQQ"])
    assert text.startswith("No result for SPY, QQQ: ")
    assert "VIXCLS" in text
    assert "Error" not in text
    assert text.endswith(".")
    assert read_rows() == []
    assert not (state / "idea-runs.json").exists()


def test_without_the_second_market_a_setup_is_its_sentence(terminal: None, state: Path) -> None:
    said = run_idea("bonds-behind-stocks-at-month-end", symbol="SPY")
    assert said == "This idea also reads IEF, and no bars of it are on this computer."
    assert read_rows() == []
    assert not (state / "idea-runs.json").exists()


def test_a_full_table_keeps_each_sentence_and_can_be_quoted(terminal: None, tmp_path: Path) -> None:
    write_vix(tmp_path)
    markets = [f"MARKET{i}" for i in range(12)]
    text = run_idea("path-after-a-fear-spike", symbol=markets)
    assert len(text) < 3000
    for symbol in markets:
        assert f"{symbol}: VIXCLS: VIX; on 985 of 1008 bars, 2019-01-02 to 2022-11-28." in text
        assert f"{symbol}: 4 separate episodes, from " in text
    assert text.count("The newest number is of 2022-11-18; ") == 1


def _library(names: tuple[str, ...]) -> None:
    """A bars library of flat stocks; the first one has the longest bars."""
    known = {}
    for place, name in enumerate(names):
        frame = flat(first=f"{2019 + place}-01-02")
        frame.index = pd.to_datetime(frame.pop("ts"), unit="s").rename(None)
        known[Market(name, "stock")] = CleanBars(frame, 0, {})
    refresh(TerminalApi(), list(known), Pacer(), today=date(2022, 12, 31), known=known)


def test_a_group_says_once_where_the_outside_file_ends(terminal: None, tmp_path: Path) -> None:
    _library(("AAA", "BBB"))
    write_vix(tmp_path)
    text = run_idea("path-after-a-fear-spike", group="stocks")
    assert text.count("VIXCLS: VIX; on ") == 1
    assert "AAA, the market with the longest bars: VIXCLS: VIX; on " in text
    assert "2019-01-02 to 2022-11-28." in text


def test_without_the_file_a_group_says_so_and_notes_nothing(terminal: None, state: Path) -> None:
    _library(("AAA", "BBB"))
    text = run_idea("path-after-a-fear-spike", group="stocks")
    assert "VIXCLS" in text
    assert "Traceback" not in text
    assert read_rows() == []
    assert not (state / "idea-runs.json").exists()
