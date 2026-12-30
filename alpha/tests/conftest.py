"""Every test gets its own home and config folders, also when one test file runs by hand.

The real LSE Terminal config folder holds the owner's data key, and our state folder holds the run
ledger. A test must never read or write either, and it reads and writes no terminal but its own: the
default address is that of the terminal the owner uses.
The check script already sets temporary folders for a full run; this fixture covers
`pytest alpha/tests/<file>` run directly.
"""

from __future__ import annotations

import base64
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import pytest
from lse_terminal.engine import broker_hub
from lse_terminal.providers import userdata

# Kept before the autouse `offline_app` replaces it, for the tests that need their real samples.
REAL_SEED_SAMPLES = userdata.seed_samples


# The hand-checked ideas of 2026-12-28. New ideas join the library and none of these may leave it.
FIRST_IDEAS = frozenset(
    {
        "52-week-high",
        "accruals",
        "asset-growth",
        "betting-against-beta",
        "carry",
        "cross-sectional-momentum",
        "crypto-momentum",
        "crypto-size",
        "gross-profitability",
        "halloween-effect",
        "high-volume-premium",
        "idiosyncratic-volatility",
        "industry-momentum",
        "insider-purchases",
        "low-volatility",
        "max-daily-return",
        "moving-average-trend",
        "net-share-issuance",
        "perpetual-funding-carry",
        "post-earnings-announcement-drift",
        "short-interest",
        "short-term-reversal",
        "size-effect",
        "tactical-trend-10-month",
        "time-series-momentum",
        "turn-of-the-month",
        "value-and-momentum-everywhere",
        "value-book-to-market",
    }
)


@pytest.fixture
def first_ideas() -> frozenset[str]:
    return FIRST_IDEAS


@pytest.fixture(autouse=True)
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LSE_TERMINAL_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("BRUE_CONNECT_HOME", str(tmp_path / "brue"))
    monkeypatch.delenv("LSE_API_KEY", raising=False)
    # A plain delenv of an unset name records nothing, so a value a test sets later would leak into
    # the next test. Setting it first makes monkeypatch restore the name to "absent".
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", "")
    monkeypatch.delenv("ALPHA_TERMINAL_STATE_DIR")
    # Nothing answers here. Without the name a call with no stand-in would ask the default address,
    # and so read bars from the owner's running terminal and use its data allowance.
    monkeypatch.setenv("ALPHA_TERMINAL_URL", "http://127.0.0.1:9")
    return home


@pytest.fixture(autouse=True)
def clean_seams(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replaces the lab, and the inputs of our bar cleaning: `clean.lookup` and `clean.clock`.

    `lookup` asks the running terminal for a market's class; here it knows none, and a test that
    needs a class sets its own. `clock` is fixed, so the same bars are cleaned the same way on any
    day. `unusual.run_lab` would start the real engine in each scan on a computer that has the lab;
    here it raises, and a test that needs an answer sets its own. Their app's own start-up work is
    replaced in `offline_app`.
    """
    from alpha_terminal.engine import clean
    from alpha_terminal.lab import LabError
    from alpha_terminal.shapes import unusual

    def no_lab(*_args: object) -> dict:
        raise LabError("The lab is not used in this test.")

    monkeypatch.setattr(clean, "lookup", lambda symbol: None)
    monkeypatch.setattr(clean, "clock", lambda: datetime(2026, 12, 9, 12, tzinfo=UTC))
    monkeypatch.setattr(unusual, "run_lab", no_lab)


@pytest.fixture(autouse=True)
def no_table_writer(monkeypatch: pytest.MonkeyPatch) -> None:
    """A recorded run starts no background write of the runs table, although the address is set.

    The writer waits two seconds before it reads the ledger. By then the test is over and its
    folders are given back, so it would read the ledger in the real home folder.
    """
    from alpha_terminal.engine import looks, runner

    for module in (looks, runner):
        monkeypatch.setattr(module, "refresh_in_background", lambda: None)


@pytest.fixture
def table_writer(no_table_writer: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """For a test of the background write: a recorded run starts it. The test waits for its end."""
    from alpha_terminal.engine import looks, runner, runs_table

    for module in (looks, runner):
        monkeypatch.setattr(module, "refresh_in_background", runs_table.refresh_in_background)


@pytest.fixture(autouse=True)
def no_downloads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Their app downloads the news itself, so a scan in a test would ask a real server for it."""

    def refuse(*_args, **_kwargs):
        raise urllib.error.URLError("no downloads in a test")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)


@pytest.fixture(autouse=True)
def offline_app(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replaces two things their `create_app()` does at start, so building the app is fast.

    `userdata.seed_samples` writes 21 MB of sample files into each new config folder, and every test
    has a new one: it does nothing here (`real_samples` brings it back).
    `broker_hub.fetch_directory` asks the vendor's server for the list of brokers from a thread:
    here it returns None, their own answer when offline with no saved copy. `create_app()` reads
    both names from their modules at each call, so the modules are the place to replace them.
    `no_downloads` refuses `urlopen`; other network calls are not guarded.
    """
    monkeypatch.setattr(userdata, "seed_samples", lambda: None)
    monkeypatch.setattr(broker_hub, "fetch_directory", lambda _cache_path: None)


@pytest.fixture
def real_samples(offline_app: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """For a test that needs their sample files: the app writes them, as for a new user."""
    monkeypatch.setattr(userdata, "seed_samples", REAL_SEED_SAMPLES)


@pytest.fixture
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Our state folder (run ledger, ideas) set by name, for a test that reads or writes in it."""
    folder = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(folder))
    return folder


@pytest.fixture
def f10() -> Callable[..., pd.DataFrame]:
    """Builds 10 daily bars from 2020-01-01: open 100+i, low/high 2 either side, close open+1.

    `f10(bar3={"open": 120.0})` changes single cells. It is a fixture because a test file may not
    import another test file (that would need a second folder on pytest's path).
    """

    def build(**bar_changes: dict) -> pd.DataFrame:
        open_ = [100.0 + i for i in range(10)]
        frame = pd.DataFrame(
            {
                "ts": [1577836800 + i * 86400 for i in range(10)],
                "open": open_,
                "high": [o + 2 for o in open_],
                "low": [o - 2 for o in open_],
                "close": [o + 1 for o in open_],
                "volume": [1000.0] * 10,
            }
        )
        for bar, changes in bar_changes.items():
            for column, value in changes.items():
                frame.loc[int(bar.removeprefix("bar")), column] = value
        return frame

    return build


@pytest.fixture
def panel_of() -> Callable[..., object]:
    """Builds the Home panel of `{symbol: (class, closes)}`: all four prices are the close.

    A fixture for the same reason as `f10`: three test files of Home use it.
    """
    from alpha_terminal.markets.bars import Panel

    def build(markets: dict[str, tuple[str, pd.Series]]) -> Panel:
        index = pd.DatetimeIndex([])
        for _, close in markets.values():
            index = index.union(close.index)
        close = pd.DataFrame({s: c.reindex(index) for s, (_, c) in markets.items()}, index=index)
        return Panel(close, close, close, close, {s: k for s, (k, _) in markets.items()})

    return build


class GrowingMarket:
    """The `lse` provider for `f10`'s kind of bars, 40 of them; bar `today` is the newest one."""

    name = "lse"

    def __init__(self) -> None:
        opened = 100.0 + np.arange(40)
        self.bars = pd.DataFrame(
            {
                "ts": 1577836800 + np.arange(40) * 86400,
                "open": opened,
                "high": opened + 2,
                "low": opened - 2,
                "close": opened + 1,
                "volume": 1000.0,
            }
        )
        self.today = 9

    def plain_bars(self, count: int) -> pd.DataFrame:
        return self.bars.iloc[:count].reset_index(drop=True)

    def configured(self) -> bool:
        return True

    def candles(self, symbol: str, timeframe: str, **kwargs: object) -> pd.DataFrame:
        return self.plain_bars(self.today + 1)


@pytest.fixture
def growing_market() -> GrowingMarket:
    return GrowingMarket()


@pytest.fixture
def by_hand() -> Callable[..., None]:
    """Writes the follow journal of an idea, or of a challenger with `beside`, line by line."""
    from alpha_terminal.follow.book import journal

    def by_hand(
        returns,
        *,
        name: str = "Always in",
        key: str = "saved-1",
        pct: float = 0.0,
        start: int = 0,
        **more,
    ) -> None:
        """A follow whose days have these returns, each with a long position."""
        first = date(2026, 1, 1) + timedelta(days=start)
        own = {"follow": key, **({"beside": more["beside"]} if "beside" in more else {})}
        plan = {"type": "start", "idea": key, "name": name, "run": 1, "symbol": "BTC/USD", **own}
        stored = {"result_sha256": "0" * 64, "bars_sha256": "0" * 64, "script": "", "hold": None}
        options = {"commission_pct": pct}
        lines = [{**plan, **stored, "kind": "run", "options": options, "start": f"{first}", **more}]
        for number, value in enumerate(returns, start=1):
            seen = {"day": f"{first + timedelta(days=number)}", "position": "long"}
            lines.append({"type": "day", **own, **seen, "return": float(value)})
        journal().add(lambda _rows: lines)

    return by_hand


@pytest.fixture
def walk400() -> pd.DataFrame:
    """400 seeded daily bars from 2010-01-01: a random walk with a small gap at each open."""
    rng = np.random.default_rng(7)
    n = 400
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.002, n))
    h = np.maximum(o, c) * 1.003
    low = np.minimum(o, c) * 0.997
    return pd.DataFrame(
        {
            "ts": 1262304000 + np.arange(n) * 86400,
            "open": o,
            "high": h,
            "low": low,
            "close": c,
            "volume": 1e3,
        }
    )


_CLEAN = """fast = df.close.rolling(5).mean(); slow = df.close.rolling(20).mean()
trades = []; e = None
for i in range(20, len(df) - 1):
    if e is None and fast[i] > slow[i]: e = i + 1
    elif e is not None and fast[i] < slow[i]:
        trades.append({"entry_i": e, "exit_i": i + 1}); e = None"""
_SHIFT = """up = (df.close.shift(-1) > df.close).to_numpy()
trades = [{"entry_i": i + 1, "exit_i": i + 2} for i in range(1, len(df) - 2) if up[i]]"""
_SAME_BAR = (
    'trades = [{"entry_i": i, "exit_i": i + 1} '
    "for i in range(1, len(df) - 1) if df.close[i] > df.open[i]]"
)
_CENTRED = """m = df.close.rolling(5, center=True).mean().to_numpy()
trades = [{"entry_i": i + 1, "exit_i": i + 2}
          for i in range(3, len(df) - 2) if df.close[i] < m[i]]"""
_FULL_MEDIAN = """mid = df.close.median()
trades = []; e = None
for i in range(1, len(df) - 1):
    if e is None and df.close[i] < mid: e = i + 1
    elif e is not None and df.close[i] > mid:
        trades.append({"entry_i": e, "exit_i": i + 1}); e = None"""


@pytest.fixture
def lookahead_scripts() -> dict[str, str]:
    """The scripts of the look-ahead order: one clean, four that read the future.

    A fixture for the same reason as `f10`: a test file may not import another test file.
    """
    return {
        "CLEAN": _CLEAN,
        "SHIFT": _SHIFT,
        "SAME_BAR": _SAME_BAR,
        "CENTRED": _CENTRED,
        "FULL_MEDIAN": _FULL_MEDIAN,
    }


SVG = "{http://www.w3.org/2000/svg}"


class ShownRun:
    """The page of the pictures of a run: its texts, and each picture by the name of its block.

    What a drawing holds is read from the `<title>` of each mark, so a test sees what the owner
    sees when the pointer stands on it.
    """

    def __init__(self, run: int) -> None:
        # Imported here, so that a test that needs no page does not load the app.
        from alpha_terminal.launcher import build_app
        from alpha_terminal.reports.pictures import show_result
        from alpha_terminal.terminal_api import TerminalApi
        from fastapi.testclient import TestClient

        client = TestClient(build_app(), base_url="http://127.0.0.1")
        self.said = show_result(run, api=TerminalApi(client=client))
        listed = client.get("/api/notebooks").json()
        (page,) = [p for p in listed if p["name"].startswith(f"Pictures of run {run} (")]
        document = client.get(f"/api/notebooks/{page['id']}")
        self.size = len(document.content)
        blocks = document.json()["blocks"]
        self.texts = [b["text"] for b in blocks if b["type"] == "text"]
        self.prose = [" ".join(text.split()) for text in self.texts]  # without the line breaks
        self.pictures = {
            b["name"]: ElementTree.fromstring(base64.b64decode(b["src"].partition(",")[2]))
            for b in blocks
            if b["type"] == "image"
        }

    def marks(self, picture: str, of: str) -> list[ElementTree.Element]:
        """The marks of one class in a picture."""
        return [g for g in self.pictures[picture].iter(f"{SVG}g") if g.get("class") == of]

    def titles(self, picture: str, of: str) -> list[str]:
        return [mark.find(f"{SVG}title").text for mark in self.marks(picture, of)]

    def notes(self, picture: str) -> list[str]:
        """The notes from the top down, each as one sentence."""
        noted = self.marks(f"{picture}, with notes", "note")
        return [" ".join(t.text for t in note.iter(f"{SVG}text")) for note in noted]


@pytest.fixture
def shown_run() -> type[ShownRun]:
    """A fixture for the same reason as `f10`: two test files read this page."""
    return ShownRun


@pytest.fixture
def without_repeat():
    """Takes the one sentence that names an earlier run of the same test out of a text."""
    said = r"The same test was made before: run \d+ on [\d-]{10}, on bars to [\d-]{10}\. "

    def cut(text: str) -> str:
        left, count = re.subn(said, "", text)
        assert count == 1, text
        return left

    return cut
