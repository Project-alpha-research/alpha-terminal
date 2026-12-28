"""Finding an idea and running it by name, and the code of every record that has some.

The tools underneath are the real ones: only the terminal (a fake client), the bars panel and the
pacer's sleep are replaced. The parametrised cases read the library itself, so a record that gets
code later is tested without a new test.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import alpha_terminal.setup_lab.load as load_module
import filelock
import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal import sweep as sweep_module
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.ideas import find
from alpha_terminal.ideas.find import find_ideas, run_idea
from alpha_terminal.ideas.library import Record, find_record, load_records
from alpha_terminal.research import bars_store
from alpha_terminal.terminal_api import TerminalApi

FIELDS = ("open", "high", "low", "close", "volume")
BARS = 600
CUTS = (260, 330, 400, 470, 540, 595)
WITH_CODE = [r for r in load_records("all") if r.run is not None]
PRICE_ONLY = [
    "52-week-high",
    "betting-against-beta",
    "cross-sectional-momentum",
    "crypto-momentum",
    "halloween-effect",
    "idiosyncratic-volatility",
    "low-volatility",
    "max-daily-return",
    "moving-average-trend",
    "tactical-trend-10-month",
    "time-series-momentum",
    "turn-of-the-month",
]
CODE_AND_VERSION = [
    pytest.param(r, version, id=r.id if version is None else f"{r.id}-{version}")
    for r in WITH_CODE
    for version in (r.run.versions or [None])
]
LAST_LINE = "'Not tested' means not run with run_idea. A test written by hand is not seen here."


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


def ids(text: str) -> list[str]:
    return re.findall(r"^([a-z0-9-]+) \| ", text, flags=re.MULTILINE)


@pytest.fixture
def only_first(monkeypatch: pytest.MonkeyPatch, first_ideas: frozenset[str]) -> list[Record]:
    """The search sees the first ideas and no later one, so an exact list stays exact."""
    records = [r for r in load_records("all") if r.id in first_ideas]
    monkeypatch.setattr(find, "load_records", lambda tier="checked": records)
    return records


def noted(state: Path) -> dict:
    path = state / "idea-runs.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# --- the code of the records -----------------------------------------------------------------


def bars(seed: int, count: int = BARS) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, count)))
    opened = np.r_[close[0], close[:-1]]
    return pd.DataFrame(
        {
            "ts": 1577836800 + np.arange(count) * 86400,
            "open": opened,
            "high": np.maximum(opened, close) * 1.002,
            "low": np.minimum(opened, close) * 0.998,
            "close": close,
            "volume": rng.integers(1000, 9000, count).astype(float),
        }
    )


def panel(markets: int = 32) -> SimpleNamespace:
    made = {f"M{i:02d}": bars(i) for i in range(markets)}
    days = pd.to_datetime(made["M00"]["ts"], unit="s")
    return SimpleNamespace(
        **{
            name: pd.DataFrame({m: f[name].to_numpy() for m, f in made.items()}, index=days)
            for name in FIELDS
        }
    )


def namespace_of(record: Record, **names: object) -> dict:
    space = dict(names)
    exec(record.run.code, space)
    return space


def script_trades(record: Record, frame: pd.DataFrame, **params: object) -> list[dict]:
    # The engine gives a script these names and no others.
    return namespace_of(record, df=frame, params=params, data={})["trades"]


def answers(record: Record, data: object, version: object = None) -> np.ndarray | list[dict]:
    if record.run.run_with == "sweep":
        return script_trades(record, data)
    name = "rule" if record.run.run_with == "setup_lab" else "factor"
    more = {} if version is None else {"version": version}
    return np.asarray(namespace_of(record, pd=pd, np=np)[name](data, **more))


def with_later_bars(data: object, cut: int, how: str) -> object:
    """The bars (or the panel) with every bar from `cut` on removed, or changed out of line."""
    frames = (
        {None: data} if isinstance(data, pd.DataFrame) else {n: getattr(data, n) for n in FIELDS}
    )
    made = {}
    for name, frame in frames.items():
        if how == "removed":
            made[name] = frame.iloc[:cut].copy()
            continue
        made[name] = frame.copy()
        columns = [c for c in frame.columns if c != "ts"]
        steps = np.random.default_rng(cut).uniform(0.2, 5, (len(frame) - cut, len(columns)))
        made[name].loc[frame.index[cut:], columns] = frame[columns].iloc[cut:].to_numpy() * steps
    return made[None] if isinstance(data, pd.DataFrame) else SimpleNamespace(**made)


@pytest.mark.parametrize(("record", "version"), CODE_AND_VERSION)
def test_every_record_with_code_runs_and_never_reads_a_later_bar(
    record: Record, version: object
) -> None:
    way = record.run.run_with
    data = panel() if way == "panel_test" else bars(3)
    whole = answers(record, data, version)
    if way == "sweep":
        assert whole
        assert all(0 <= t["entry_i"] < t["exit_i"] < BARS for t in whole)
        assert any(t["exit_i"] < CUTS[0] for t in whole)
    elif way == "setup_lab":
        assert whole.shape == (BARS,)
        assert whole.dtype == bool
        assert 0 < whole[: CUTS[0]].sum() < CUTS[0]
    else:
        assert whole.shape == data.close.shape
        assert np.isfinite(whole[: CUTS[0]]).any()
        assert np.isfinite(whole[-1]).all()
    for cut in CUTS:
        for how in ("changed", "removed"):
            again = answers(record, with_later_bars(data, cut, how), version)
            if way == "sweep":
                # Cut bars end at cut - 1, where a script closes what is still open.
                before = [t for t in whole if t["exit_i"] < cut - 1]
                assert [t for t in again if t["exit_i"] < cut - 1] == before
            else:
                np.testing.assert_array_equal(again[:cut], whole[:cut])


def test_the_library_has_code_for_each_way_to_run() -> None:
    assert {r.id: r.run.run_with for r in WITH_CODE}.items() >= {
        "moving-average-trend": "sweep",
        "52-week-high": "panel_test",
        "short-term-reversal": "panel_test",
        "max-daily-return": "panel_test",
        "high-volume-premium": "setup_lab",
    }.items()
    assert all("our version" in r.run.differs for r in WITH_CODE)


@pytest.mark.parametrize(
    "record", [r for r in WITH_CODE if r.run.run_with == "panel_test"], ids=lambda r: r.id
)
def test_a_market_that_lacks_18_of_252_days_still_has_a_value(record: Record) -> None:
    data = panel()
    for name in FIELDS:
        getattr(data, name).iloc[-250:-16:13, 0] = np.nan
    assert data.close.iloc[-252:, 0].isna().sum() == 18
    assert np.isfinite(answers(record, data)[-1, 0])


def test_the_averages_script_gives_the_trade_worked_out_by_hand() -> None:
    frame = pd.DataFrame({"close": [10.0, 10, 10, 12, 12, 8, 8, 8]})
    trades = script_trades(find_record("moving-average-trend"), frame, average_bars=3)
    assert trades == [{"entry_i": 4, "exit_i": 6}]


def test_the_volume_rule_marks_the_large_day_and_not_equal_days() -> None:
    frame = pd.DataFrame({"volume": [100.0] * 60})
    frame.loc[55, "volume"] = 500.0
    marked = answers(find_record("high-volume-premium"), frame)
    assert np.flatnonzero(marked).tolist() == [55]


# --- run_idea --------------------------------------------------------------------------------


@pytest.fixture
def one_market(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A terminal with 600 bars for each symbol; the list holds the symbols it was asked for."""
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        symbol = request.url.params.get("symbol", "")
        if request.url.path == "/api/instruments":
            return httpx.Response(200, json=[])
        asked.append(symbol)
        if symbol == "DOWN":
            return httpx.Response(502, json={"detail": "candles failed"})
        if symbol == "NONE":
            return httpx.Response(200, json={"candles": []})
        return httpx.Response(200, json={"candles": bars(3).to_numpy().tolist()})

    def fake() -> TerminalApi:
        client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://127.0.0.1")
        return TerminalApi(client=client)

    monkeypatch.setattr(load_module, "TerminalApi", fake)
    return asked


@pytest.fixture
def swept(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """A terminal whose backtest route answers run 5, 6, ...; the list holds each body sent
    and the seconds it was given."""
    bodies: list[dict] = []

    def post(path: str, body: dict, *, timeout: float | None = None) -> dict:
        bodies.append({**body, "timeout": timeout})
        if body["symbol"] == "GLD":
            raise sweep_module.TerminalApiError("candles failed", 502)
        run_id = 0 if body["symbol"] == "TLT" else 4 + len(bodies)
        return {"stats": {"alphaRunId": run_id, "totalTrades": 3}}

    fake = SimpleNamespace(post=post, close=lambda: None)
    monkeypatch.setattr(sweep_module, "TerminalApi", lambda url: fake)
    monkeypatch.setattr(sweep_module, "Pacer", lambda: SimpleNamespace(wait=lambda: None))
    return bodies


def today() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


def test_a_setup_record_is_one_run_one_row_and_one_note(state: Path, one_market) -> None:
    before = today()
    text = run_idea("high-volume-premium")
    record = find_record("high-volume-premium")
    head, tool = text.split("Setup Lab: ", 1)
    places = [
        head.index(part)
        for part in (record.name, record.run.rule, record.run.differs, "Gervais, Kaniel")
    ]
    assert places == sorted(places)
    assert places[0] == 0
    assert tool.startswith("SPY daily bars")
    assert "h=20 " in tool
    assert "h=5 " not in tool
    assert len(text) < 3000
    assert one_market == ["SPY"]
    (row,) = read_rows()
    (note,) = noted(state)["high-volume-premium"]
    assert note["run"] == row["run_index"] == 1
    assert row["options"]["warmup"] == 50
    assert before <= note["day"] <= today()
    assert "high-volume-premium" not in ids(find_ideas(tested=False, limit=50))
    listed = find_ideas(tested=True)
    assert ids(listed) == ["high-volume-premium"]
    assert f"tested: run 1 on {note['day']}" in listed


def test_the_symbol_named_wins_over_the_record(one_market) -> None:
    assert "Setup Lab: IWM daily bars" in run_idea("high-volume-premium", symbol="IWM")
    assert one_market == ["IWM"]


@pytest.mark.parametrize(
    ("symbol", "said"),
    [("DOWN", "candles failed"), ("NONE", "LSE sent no daily bars for NONE.")],
)
def test_an_error_is_the_answer_and_nothing_is_noted(
    state: Path, one_market, symbol: str, said: str
) -> None:
    text = run_idea("high-volume-premium", symbol=symbol)
    assert said in text
    assert "Rule:" not in text
    assert noted(state) == {}


def test_a_sweep_goes_to_the_records_markets_and_prints_once(
    state: Path, swept: list[dict], capsys: pytest.CaptureFixture[str]
) -> None:
    text = run_idea("moving-average-trend")
    assert capsys.readouterr().out == ""
    assert [b["symbol"] for b in swept] == ["SPY", "QQQ", "GLD", "TLT"]
    assert swept[0]["script"].startswith("# run: SPY 1d\n")
    assert text.count(sweep_module.HEADER) == 1
    assert len(text) < 3000
    # GLD was refused and TLT was not recorded: neither is a run that can be found again.
    assert [note["run"] for note in noted(state)["moving-average-trend"]] == [5, 6]


def test_a_sweep_of_one_symbol(swept: list[dict]) -> None:
    run_idea("moving-average-trend", symbol="IWM", seconds=100)
    (sent,) = swept
    assert sent["symbol"] == "IWM"
    assert 0 < sent["timeout"] <= 95  # the sweep keeps 5 of the 100 seconds for itself


def test_a_ranking_is_recorded_under_the_ideas_name(
    state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bars_store, "load_panel", lambda asset_class: panel())
    text = run_idea("52-week-high", symbol="SPY")
    assert "A panel reading: no order fills were simulated." in text
    assert "SPY was not used" in text
    (row,) = read_rows()
    assert (row["options"]["name"], row["options"]["horizon"]) == ("52-week-high", 20)
    code = find_record("52-week-high").run.code
    assert row["script_hash"] == hashlib.sha256(code.encode()).hexdigest()
    assert row["readings"]["alphaPanelLookaheadFlags"] == 0
    assert [note["run"] for note in noted(state)["52-week-high"]] == [1]
    assert len(text) < 3000


def test_a_ranking_without_bars_is_a_sentence(state: Path) -> None:
    assert run_idea("52-week-high").startswith("The panel holds 0 markets")
    (state / "bars").mkdir(parents=True)
    (state / "bars" / "index.json").write_text("{", encoding="utf-8")
    assert run_idea("52-week-high").startswith("The bars library index cannot be read")
    assert noted(state) == {}


def test_an_unknown_id_and_a_record_without_code_are_sentences() -> None:
    assert run_idea("nope").startswith("No library record named nope.")
    assert run_idea("accruals") == (
        "This idea has no code yet. Its page says what to build. "
        "ALPHA's note on data (old pipeline, before LSE): " + find_record("accruals").can_test_today
    )
    assert "Its page says what to build. ALPHA's note on data (old" in run_idea("carry")


def test_two_runs_at_once_are_both_kept(state: Path, one_market) -> None:
    # The test is the other writer: it holds the lock, so the two runs are sure to overlap.
    state.mkdir()
    path = state / "idea-runs.json"
    other = {"run": 99, "day": "2026-01-02"}
    with ThreadPoolExecutor(1) as pool:
        with filelock.FileLock(f"{path}.lock"):
            running = pool.submit(run_idea, "high-volume-premium")
            deadline = time.monotonic() + 60
            while not read_rows() and not running.done() and time.monotonic() < deadline:
                time.sleep(0.02)
            assert len(read_rows()) == 1
            time.sleep(0.5)
            assert not running.done()
            assert noted(state) == {}
            path.write_text(json.dumps({"high-volume-premium": [other]}), encoding="utf-8")
        assert "not noted" not in running.result(timeout=60)
    first, second = noted(state)["high-volume-premium"]
    assert first == other
    assert second["run"] == 1


def test_a_damaged_note_file_never_withholds_the_result(state: Path, one_market) -> None:
    state.mkdir()
    (state / "idea-runs.json").write_text("[", encoding="utf-8")
    text = run_idea("high-volume-premium")
    assert "Setup Lab: SPY" in text
    assert "This run was not noted as tried" in text
    assert "Move the file aside" in text
    assert (state / "idea-runs.json").read_text(encoding="utf-8") == "["
    listed = find_ideas("price only", tested=False)
    assert "Move the file aside" in listed
    assert "| not tested" not in listed
    assert ids(listed)


# --- find_ideas ------------------------------------------------------------------------------


def test_price_only_keeps_these_twelve_of_the_first(only_first) -> None:
    text = find_ideas("price only", limit=50)
    assert sorted(ids(text)) == PRICE_ONLY
    assert len(text) < 3000
    assert text.endswith(LAST_LINE)
    assert "Ideas that matched and are not shown: 0." in text


def test_price_only_that_holds_weeks(only_first) -> None:
    assert sorted(ids(find_ideas("Price only, holds weeks"))) == [
        "crypto-momentum",
        "max-daily-return",
        "moving-average-trend",
        "time-series-momentum",
    ]


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("holds days", ["perpetual-funding-carry", "short-term-reversal", "turn-of-the-month"]),
        ("crypto weeks funding", []),
        ("crypto, funding", ["perpetual-funding-carry"]),
        ("lottery, big jump", ["max-daily-return"]),
        ("200-bar average", ["moving-average-trend"]),
        ("stocks, holds months, funding", []),
        ("ranking", ["52-week-high", "max-daily-return", "short-term-reversal"]),
        ("setups", ["high-volume-premium"]),
    ],
)
def test_the_words_of_the_text_narrow_the_list(only_first, text: str, found: list[str]) -> None:
    assert sorted(ids(find_ideas(text, limit=50))) == found


def test_the_market_words_keep_multi_market_ideas(only_first) -> None:
    crypto = ids(find_ideas("crypto", limit=50))
    stocks = ids(find_ideas("stocks", limit=50))
    assert "carry" in crypto
    assert "carry" in stocks
    assert "crypto-size" in crypto
    assert "crypto-size" not in stocks
    assert "accruals" not in crypto


def test_records_with_code_come_first_then_those_not_tested(one_market, only_first) -> None:
    coded = sorted(r.id for r in only_first if r.run is not None)
    run_idea("high-volume-premium")
    listed = ids(find_ideas(limit=len(coded) + 2))
    assert listed[: len(coded)] == [
        *(i for i in coded if i != "high-volume-premium"),
        "high-volume-premium",
    ]
    assert listed[len(coded) :] == ["accruals", "asset-growth"]
    assert sorted(ids(find_ideas(with_code=True, limit=50))) == coded
    assert not set(ids(find_ideas(with_code=False, limit=50))) & set(coded)


def test_a_line_says_what_the_idea_is_and_what_it_needs() -> None:
    line = next(x for x in find_ideas("price only").splitlines() if x.startswith("max-daily"))
    for part in ("weeks to months", "price only", "code: yes", "not tested"):
        assert part in line
    line = next(x for x in find_ideas("accounting adjustments").splitlines() if "|" in x)
    for part in ("accruals", "accounting data: earnings, cash flow, assets", "code: no"):
        assert part in line


def test_a_line_names_the_market_of_its_record(only_first) -> None:
    lines = {line.split(" | ")[0]: line for line in find_ideas("crypto", limit=50).splitlines()}
    assert "| crypto |" in lines["crypto-size"]
    assert "| several markets |" in lines["carry"]
    assert "| US stocks |" in find_ideas("accounting adjustments")


def test_no_match_says_what_to_change_and_counts_nothing() -> None:
    text = find_ideas("zebra umbrella")
    assert text.startswith("No idea fits these words. Use fewer or other words.")
    assert "not shown" not in text
    assert "No idea fits" not in find_ideas("price only", limit=0)


def test_the_limit_and_the_length_leave_out_whole_ideas_and_count_them() -> None:
    text = find_ideas(limit=3)
    assert len(ids(text)) == 3
    assert f"Ideas that matched and are not shown: {len(load_records()) - 3}." in text
    text = find_ideas(imported=True, limit=500)
    assert len(text) < 3000
    shown = len(ids(text))
    assert shown > 5
    assert f"Ideas that matched and are not shown: {len(load_records('all')) - shown}." in text
    assert text.endswith(LAST_LINE)


def test_the_module_adds_no_ledger_row_of_its_own() -> None:
    find.find_ideas()
    assert read_rows() == []
