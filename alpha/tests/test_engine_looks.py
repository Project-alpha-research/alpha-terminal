"""Every recorded look reaches the Research runs table, or says that it was not recorded.

The scripts are real child processes: the fault was that a script ended before its background
write, which no call inside one process can show. Only the network under `httpx` is replaced, since
a test may run where no port can be opened; what a child sends goes to the real app afterwards.
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import alpha_terminal.engine.runs_table as runs_table
import numpy as np
import pandas as pd
import pytest
from alpha_terminal import files
from alpha_terminal.engine.ledger import append_row, ledger_path, read_rows
from alpha_terminal.engine.recorded import record_look
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.engine.trials import earlier_looks
from alpha_terminal.launcher import build_app
from alpha_terminal.setup_lab import setup_lab
from alpha_terminal.stress import stress
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient
from filelock import FileLock

panel_entry = importlib.import_module("alpha_terminal.research.panel_test")
SENTENCE = "Not recorded; not in the try count. The run ledger could not be written: "
SCRIPT = '# run: TEST 1d\ntrades = [{"entry_i": 2, "exit_i": 5}, {"entry_i": 8, "exit_i": 20}]'


@pytest.fixture(autouse=True)
def folder(state) -> None:
    """Each test, and each child it starts, records in its own state folder."""


@pytest.fixture
def api() -> TerminalApi:
    return TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))


def child(code: str, *args: object, url: str | None) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != "ALPHA_TERMINAL_URL"}
    if url is not None:
        env["ALPHA_TERMINAL_URL"] = url
    return subprocess.run(
        [sys.executable, "-c", code, *map(str, args)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )


# Every request of the child is kept in a file, also one to the default address: with no address
# from the launcher, a request sent there by mistake would reach the owner's running terminal.
LAB = """
import json, sys
import httpx
import pandas as pd

def keep(self, request):
    with open(sys.argv[1], "a") as sent:
        sent.write(json.dumps([request.method, request.url.path, request.content.decode()]) + "\\n")
    return httpx.Response(503)

httpx.HTTPTransport.handle_request = keep
from alpha_terminal.setup_lab import setup_lab
price = [100.0 + i % 7 for i in range(60)]
bars = pd.DataFrame({"ts": [1577836800 + i * 86400 for i in range(60)], "open": price,
                     "high": [p + 1 for p in price], "low": [p - 1 for p in price],
                     "close": price, "volume": 1000.0})
setup_lab(bars, lambda d: d.close > 104, symbol="SPY", horizons=(1,), commission_pct=0.1)
"""


def test_a_script_that_ends_at_once_still_sends_its_look(tmp_path: Path, api: TerminalApi) -> None:
    child(LAB, tmp_path / "sent", url="http://127.0.0.1:9")
    (sent,) = (tmp_path / "sent").read_text().splitlines()
    method, path, body = json.loads(sent)
    assert (method, path) == ("POST", "/api/data/import")
    api.post(path, json.loads(body))
    rows = api.get("/api/data/alpha_runs/rows")["rows"]
    assert [(r["run"], r["kind"], r["m_spy"]) for r in rows] == [(1, 4, 1)]


def test_without_the_launcher_address_a_script_sends_nothing(tmp_path: Path) -> None:
    child(LAB, tmp_path / "sent", url=None)
    assert [row["kind"] for row in read_rows()] == ["setup_lab"]
    assert not (tmp_path / "sent").exists()


def join_writers() -> None:
    for thread in threading.enumerate():
        if thread.name == "alpha-runs-table":
            thread.join(timeout=30)


def test_a_burst_is_a_few_writes_and_ends_on_the_last_run(
    api: TerminalApi, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    posts: list[str] = []

    class Counted(TerminalApi):
        def post(self, path, body, **more):  # type: ignore[no-untyped-def]
            posts.append(path)
            return super().post(path, body, **more)

    app = build_app()
    monkeypatch.setattr(
        runs_table,
        "TerminalApi",
        lambda *_a, **_k: Counted(client=TestClient(app, base_url="http://127.0.0.1")),
    )
    monkeypatch.setenv("ALPHA_TERMINAL_URL", "http://127.0.0.1:9")
    for _ in range(20):
        append_row({"kind": "run", "market": "SPY|1d"})
        runs_table.refresh_in_background()
    join_writers()
    assert 1 <= len(posts) <= 3
    assert api.get("/api/data/alpha_runs/rows")["rows"][-1]["run"] == 20
    assert caplog.records == []


def test_a_look_during_a_write_is_written_after_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """The case a burst does not reach: the first write has read the ledger already."""
    monkeypatch.setenv("ALPHA_TERMINAL_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(runs_table, "WAIT_SECONDS", 0)
    reading, go_on, seen = threading.Event(), threading.Event(), []

    def slow_write(_api: TerminalApi) -> None:
        seen.append(len(read_rows()))
        reading.set()
        assert go_on.wait(20)

    monkeypatch.setattr(runs_table, "write_runs_table", slow_write)
    append_row({"kind": "run"})
    runs_table.refresh_in_background()
    assert reading.wait(20)
    for _ in range(5):
        append_row({"kind": "run"})
        runs_table.refresh_in_background()
    go_on.set()
    join_writers()
    assert seen == [1, 6]


# A second look while the first write still waits for its answer: the longest a script can be held.
TWO_LOOKS = """
import time
import httpx

def silent(self, request):  # it takes the call, and never answers
    time.sleep(request.extensions["timeout"]["read"])
    raise httpx.ReadTimeout("silent", request=request)

httpx.HTTPTransport.handle_request = silent
from alpha_terminal.engine import runs_table
from alpha_terminal.engine.ledger import append_row
append_row({"kind": "run"})
runs_table.refresh_in_background()
time.sleep(3)
append_row({"kind": "run"})
runs_table.refresh_in_background()
print(time.time())
"""


def test_a_silent_terminal_holds_the_end_of_a_script_for_at_most_15_seconds() -> None:
    done = child(TWO_LOOKS, url="http://127.0.0.1:9")
    held = time.time() - float(done.stdout)
    assert 5 < held <= 15
    assert (
        "The terminal is running but did not answer /api/data/import in time. "
        "Try again in a minute." in done.stderr
    )


def panel() -> SimpleNamespace:
    steps = np.random.default_rng(2).standard_normal((300, 60))
    days = pd.date_range("2021-01-04", periods=300, freq="D")
    close = pd.DataFrame(100 * np.exp(np.cumsum(steps * 0.01, axis=0)), index=days)
    close.columns = [f"M{i}" for i in range(60)]
    return SimpleNamespace(open=close, high=close, low=close, close=close, volume=close * 0 + 1)


def test_each_call_says_the_same_sentence_when_the_ledger_is_locked(
    walk400: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    AlphaEngine().run(SCRIPT, walk400, "TEST", "1d", {"commission_pct": 0.1})
    row = read_rows()[0]
    monkeypatch.setattr(files, "LOCK_TIMEOUT", 0)
    path = ledger_path()
    lock = FileLock(f"{path}.lock")
    reads = 0

    def clock() -> float:
        """Take the lock once `stress` has read the run it looks at; it needs the ledger for it."""
        nonlocal reads
        reads += 1
        if reads == 2:
            lock.acquire()
        return 0.0

    try:
        told = {"stress": stress(1, clock=clock)}
        assert lock.is_locked
        told["record_look"] = record_look(row, "costs", {})
        lab = setup_lab(walk400, lambda d: d.close > d.open, symbol="SPY", commission_pct=0.1)
        told["setup_lab"] = lab.text
        ranked = panel_entry.panel_test(lambda p: p.close.pct_change(5), name="m", panel=panel())
        told["panel"] = ranked["text"]
    finally:
        lock.release()
    whole = (
        f"{SENTENCE}{path}.lock is held by another program for more than 0 seconds: "
        "close that program, then try again."
    )
    assert {name: whole in text for name, text in told.items()} == dict.fromkeys(told, True)
    assert (lab.data["run_id"], ranked["runId"]) == (0, 0)
    assert len(read_rows()) == 1


@pytest.mark.parametrize("call", ["setup_lab", "panel", "panel error", "stress", "record_look"])
def test_each_recorded_look_starts_the_refresh_and_names_its_engine(
    call: str, table_writer: None, walk400: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ALPHA_TERMINAL_URL")  # the first run is only the input: it starts no write
    AlphaEngine().run(SCRIPT, walk400, "TEST", "1d", {"commission_pct": 0.1})
    monkeypatch.setenv("ALPHA_TERMINAL_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(runs_table, "WAIT_SECONDS", 0)
    seen: list[int] = []
    monkeypatch.setattr(runs_table, "write_runs_table", lambda _api: seen.append(len(read_rows())))
    if call == "setup_lab":
        setup_lab(walk400, lambda d: d.close > d.open, symbol="SPY", commission_pct=0.1)
    elif call == "panel":
        panel_entry.panel_test(lambda p: p.close.pct_change(5), name="m", panel=panel())
    elif call == "panel error":
        with pytest.raises(panel_entry.PanelTestError):
            panel_entry.panel_test(lambda p: p.nothing, name="m", panel=panel())
    elif call == "stress":
        stress(1)
    else:
        record_look(read_rows()[0], "costs", {})
    join_writers()
    assert seen == [2]
    run, look = read_rows()
    assert (look["engine"], look["engine_version"]) == (run["engine"], run["engine_version"])


def test_a_setup_asked_again_says_that_it_adds_no_try(walk400: pd.DataFrame) -> None:
    def ask(bars: pd.DataFrame = walk400, horizons: tuple[int, ...] = (1, 5)) -> tuple[str, tuple]:
        found = setup_lab(bars, lambda d: d.close > d.open, symbol="SPY", horizons=horizons)
        return found.text, earlier_looks(read_rows(), "SPY|1d", "")

    first, counted = ask()
    again, still = ask()
    assert "Each horizon counted as one try (run 1)." in first
    assert "The same look was made before, so it adds no try (run 2)." in again
    assert "counted as one try" not in again
    assert (counted, counted[0]) == (still, 2)
    for number, other in ((3, ask(horizons=(1, 3))), (4, ask(bars=walk400.iloc[:-5]))):
        assert f"Each horizon counted as one try (run {number})." in other[0]
    assert earlier_looks(read_rows(), "SPY|1d", "")[0] == 6
