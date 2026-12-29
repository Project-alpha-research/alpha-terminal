"""`why_losing`: planted losses through the app, a made-up calendar, and what the answer says."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest
from alpha_terminal.checks import table
from alpha_terminal.engine.ledger import append_row, ledger_path, read_rows
from alpha_terminal.engine.recorded import SURVIVORS, load_run
from alpha_terminal.engine.run_store import store_result
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.launcher import build_app
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.terminal_api import TerminalApi
from alpha_terminal.why_losing import answer, why_losing
from fastapi.testclient import TestClient

DAY = 86400
START = 1577836800  # 2020-01-01
EVERY_10 = 'trades = [{"entry_i": i, "exit_i": i + 8} for i in range(1, len(df) - 9, 10)]'
TITLES = ("Fed Interest Rate Decision", "Inflation Rate YoY JAN", "Non Farm Payrolls JAN")
LOOKS_BACK = "This looks back on days that are known now. It explains and does not predict."

pytestmark = pytest.mark.usefixtures("state")


def on(bar: int) -> str:
    return f"{datetime.fromtimestamp(START + bar * DAY, UTC):%Y-%m-%d}"


def bars(moves: np.ndarray, step: int = DAY) -> pd.DataFrame:
    """Each bar opens at the close before it, so a trade from open to open earns whole moves."""
    close = 100 * np.cumprod(1 + moves)
    opened = np.r_[100.0, close[:-1]]
    high, low = np.maximum(opened, close), np.minimum(opened, close)
    prices = {"open": opened, "high": high, "low": low, "close": close, "volume": 1e3}
    return pd.DataFrame({"ts": START + np.arange(len(moves)) * step, **prices})


def calendar(*release_bars: int, since: str = "2019-01-02", status: int = 200) -> TerminalApi:
    """A terminal whose calendar holds one old release of each kind, and Fed days on the bars."""
    rows = [{"event": title, "datetime": f"{since}T13:30:00Z"} for title in TITLES]
    rows += [{"event": TITLES[0], "datetime": f"{on(bar)}T19:00:00Z"} for bar in release_bars]

    def reply(request: httpx.Request) -> httpx.Response:
        asked = request.url.params
        if status != 200:
            return httpx.Response(status, json={"detail": "The calendar is closed."})
        found = [
            row
            for row in rows
            if asked["event"] in row["event"] and row["datetime"] >= asked.get("start", "")
        ]
        return httpx.Response(200, json=found)

    client = httpx.Client(transport=httpx.MockTransport(reply), base_url="http://127.0.0.1")
    return TerminalApi(client=client)


def backtest(moves: np.ndarray, script: str = EVERY_10, frame: str = "1d", **options) -> int:
    step = DAY if frame == "1d" else 3600
    AlphaEngine().run(script, bars(moves, step), "T", frame, {"commission_pct": 0, **options})
    return len(read_rows())


@pytest.fixture
def quiet() -> np.ndarray:
    return np.random.default_rng(2).normal(0.0006, 0.004, 600)


@pytest.fixture
def falling(quiet: np.ndarray) -> np.ndarray:
    """The market falls for 60 bars from bar 300."""
    quiet[300:360] = np.random.default_rng(3).normal(-0.006, 0.004, 60)
    return quiet


@pytest.fixture
def through_app() -> Callable[[np.ndarray], int]:
    """Makes one backtest through the app; the answer is its run number."""
    held: dict[str, pd.DataFrame] = {}

    class Bars:
        name = "lse"

        def configured(self) -> bool:
            return True

        def candles(self, symbol: str, timeframe: str, **kwargs: object) -> pd.DataFrame:
            return held["bars"]

    app = build_app()
    app.state.registry.register(Bars())
    client = TestClient(app, base_url="http://127.0.0.1")

    def send(moves: np.ndarray) -> int:
        held["bars"] = bars(moves)
        body = {"engine": "python", "provider": "lse", "symbol": "TEST", "timeframe": "1d"}
        body |= {"script": EVERY_10, "limit": 0, "options": {"commission_pct": 0}}
        sent = client.post("/api/backtest", json=body)
        assert sent.status_code == 200, sent.text
        return sent.json()["stats"]["alphaRunId"]

    return send


def first_line(text: object) -> str:
    return str(text).split("\n")[0]


def test_a_market_fall_is_the_first_line(through_app, falling: np.ndarray) -> None:
    found = why_losing(through_app(falling), on(300), on(359), api=calendar())
    assert re.match(r"The largest cause is the market's fall: about \d+% of the", first_line(found))
    assert re.search(
        r"The market fell\. With the position it holds on average \(\d+% of the account\), "
        r"the run would have lost about \d+% of this anyway\.",
        found.text,
    )
    market = float(np.prod(1 + falling[300:360]) - 1)
    assert f"From the close of {on(299)} to the close of {on(359)} (60 bars)" in found.text
    assert f"the market moved {market:+.1%}" in found.text
    assert "when_trades(1)" in found.text


def test_one_bad_trade_is_the_first_line(through_app, quiet: np.ndarray) -> None:
    quiet[290:330] = 0.0
    quiet[302], quiet[309] = -0.20, 0.25
    run = through_app(quiet)
    found = why_losing(run, on(291), on(329), api=calendar())
    assert first_line(found).startswith("The largest cause is the three worst trades: about ")
    assert "luck_check(1)" in found.text
    # Also when the stretch ends while the trade is open.
    found = why_losing(run, on(291), on(305), api=calendar())
    # Two trades were open by then, so they are not called three.
    assert first_line(found).startswith("The largest cause is the worst trades: about ")
    assert re.search(rf"{on(301)}  {on(309)}  long  -20\.0%", found.text)


def test_a_data_jump_is_the_first_line(through_app, quiet: np.ndarray) -> None:
    quiet[302] = -0.55
    found = why_losing(through_app(quiet), api=calendar())
    assert first_line(found).startswith("The largest cause is the price jumps: about ")
    assert f"({on(302)})" in found.text
    assert "over 50% up or 30% down" in found.text
    # The table shows the jump in its trade; the share of the trades says that it leaves it out.
    assert re.search(rf"{on(301)}  {on(309)}  long  -5\d\.\d%", found.text)
    assert "a usual losing trade of this run outside the days with a price jump" in found.text


def test_the_three_worst_trades_are_those_of_the_bars(falling: np.ndarray) -> None:
    run = backtest(falling)
    found = why_losing(run, on(304), on(355), api=calendar())
    # The whole account is in each trade without costs, so a trade earns the moves of its bars.
    expected = []
    for trade in load_run(run).result["trades"]:
        first, last = ((trade[k] - START) // DAY for k in ("entry_ts", "exit_ts"))
        held = [i for i in range(first, last) if 304 <= i <= 355]
        if held:
            expected.append((falling[held].sum(), on(first), on(last)))
    lines = [f"{a}  {b}  long  {moved:+.1%}" for moved, a, b in sorted(expected)[:3]]
    assert "\n".join(lines) in found.text
    assert found.text.count("  long  ") == 3


def test_release_days_come_from_the_calendar(quiet: np.ndarray) -> None:
    days = [303, 313, 323, 333, 343]
    quiet[295:350] = np.random.default_rng(4).normal(0.0, 0.001, 55)
    quiet[days] = -0.03
    quiet[[309, 319, 329, 339, 349]] = 0.03
    run = backtest(quiet)
    with_days = why_losing(run, on(300), on(348), api=calendar(*days))
    assert with_days.data["shares"]["releases"] > 0.8
    assert "Days of Fed decisions, US inflation and payrolls (5 in this stretch)" in with_days.text
    without = why_losing(run, on(300), on(348), api=calendar())
    assert without.data["shares"]["releases"] == 0
    assert re.search(r"Little or nothing: [^.]*\breleases\b", without.text)


def test_costs_and_wild_days_have_their_words(quiet: np.ndarray) -> None:
    script = 'trades = [{"entry_i": i, "exit_i": i + 1} for i in range(1, len(df) - 2, 2)]'
    found = why_losing(backtest(np.zeros(200), script, commission_pct=0.1), api=calendar())
    assert first_line(found).startswith("The largest cause is the commission: about 100% of the")
    assert "real_costs(1)" in found.text
    quiet[300:360] = np.where(np.arange(60) % 2, 0.040, -0.042)
    found = why_losing(backtest(quiet), on(300), on(359), api=calendar())
    assert "The market's usual daily move was larger than in the rest of the run." in found.text
    assert "the days were wilder, not which way they went" in found.text


def test_a_short_run_loses_from_a_rise(falling: np.ndarray) -> None:
    script = EVERY_10.replace('"exit_i"', '"dir": "short", "exit_i"')
    found = why_losing(backtest(-falling, script), on(300), on(359), api=calendar())
    assert "the market's rise" in first_line(found)
    assert re.search(r"The market rose\. With .* \(\d+% of the account, short\)", found.text)


def test_the_answer_when_nothing_is_settled() -> None:
    none = dict.fromkeys(("costs", "volatility", "releases", "data"), 0.0)
    names = {"market": "the market's fall", "trades": "the three worst trades"}
    assert answer({"market": 0.80, "trades": 0.75, **none}, names) == (
        "Not settled: the market's fall and the three worst trades can each account for about "
        "the same part."
    )
    assert answer({"market": 0.40, "trades": 0.10, **none}, names) == (
        "Not settled: no cause accounts for half of the loss. The largest is the market's fall, "
        "with about 40%."
    )
    assert answer({"market": 0.0, "trades": 0.0, **none}, names) == (
        "Not settled: none of the causes accounts for a part of the loss."
    )


@pytest.mark.parametrize(
    ("api", "why"),
    [
        (calendar(status=500), "The calendar is closed."),
        (calendar(since="2025-01-02"), "the calendar begins on 2025-01-02"),
    ],
)
def test_a_calendar_that_cannot_help_leaves_five_causes(falling, api: TerminalApi, why) -> None:
    found = why_losing(backtest(falling), on(300), on(359), api=api)
    assert set(found.data["shares"]) == {"market", "trades", "costs", "data", "volatility"}
    (line,) = [x for x in found.text.split("\n") if x.startswith("Releases were not looked at: ")]
    assert why in line
    assert not re.search(r"Little or nothing: [^.]*releases", found.text)
    assert "the market's fall" in first_line(found)


def test_bars_that_are_not_daily_leave_out_the_causes_of_days(falling: np.ndarray) -> None:
    found = why_losing(backtest(falling, frame="1h"), api=calendar())
    assert set(found.data["shares"]) == {"market", "trades", "costs", "volatility"}
    assert "Releases were not looked at: the bars of this run are not daily." in found.text
    assert "Data jumps were not looked at: the bars of this run are not daily." in found.text
    assert "daily move" not in found.text


def test_what_cannot_be_answered_is_one_sentence_and_no_row(falling: np.ndarray) -> None:
    run = backtest(falling)
    rising = backtest(np.full(100, 0.002))
    idle = backtest(falling, "trades = []")
    moved = backtest(falling, 'df["ts"] += 60\n' + EVERY_10)
    broke = backtest(falling, 'trades = [{"entry_i": 1, "exit_i": 590, "qty": 50000}]')
    # Up 50% and down 40%: the account lost, while its two returns add up to a gain.
    swings = backtest(np.r_[0.0, 0.0, 0.5, -0.4, 0.0], 'trades = [{"entry_i": 1, "exit_i": 4}]')
    count = len(read_rows())
    told = {
        "There is no run 99": why_losing(99),
        f"Run {run} has no return from 2010-01-01 to 2010-02-01. Its bars go from 2020-01-01 to": (
            why_losing(run, "2010-01-01", "2010-02-01")
        ),
        f"Run {run} has no return from 2030-01-01 to": why_losing(run, "2030-01-01"),
        "The end 2020-03-01 is before the start": why_losing(run, "2020-05-01", "2020-03-01"),
        "Write each day as YYYY-MM-DD": why_losing(run, "spring 2020"),
        f"Run {run} gained": why_losing(run, on(1), on(250)),
        f"Run {rising} never closed below": why_losing(rising),
        f"Run {idle} made no trades": why_losing(idle),
        f"The script of run {moved} changes the times": why_losing(moved),
        f"Run {broke} lost the whole account": why_losing(broke),
        f"Run {swings} lost 10.0%": why_losing(swings, on(2), on(3)),
    }
    for start, reading in told.items():
        assert reading.text.startswith(start)
        assert "\n" not in reading.text and reading.data == {}
    gained = told[f"Run {run} gained"].text
    assert re.fullmatch(
        rf"Run {run} gained \d+\.\d% in these days\. "
        r"Its deepest fall was from 20\d\d-\d\d-\d\d to 20\d\d-\d\d-\d\d\.",
        gained,
    )
    assert len(read_rows()) == count


def test_a_run_stored_without_trade_prices_says_so(falling: np.ndarray) -> None:
    result = load_run(backtest(falling)).result
    old = [{k: v for k, v in t.items() if k != "entry_price"} for t in result["trades"]]
    append_row({**read_rows()[0], "result_sha256": store_result({**result, "trades": old})})
    assert why_losing(2).text == (
        "Run 2 was recorded before trade prices were kept. Run the test again."
    )
    assert len(read_rows()) == 2


def test_later_bars_leave_data_releases_and_costs(falling: np.ndarray) -> None:
    falling[[312, 324]] = -0.35, -0.03
    later = falling.copy()
    later[360:] = np.random.default_rng(9).normal(0, 0.03, 240)
    found = [
        why_losing(backtest(moves, commission_pct=0.1), on(300), on(359), api=calendar(324)).data
        for moves in (falling, later)
    ]
    for cause in ("data", "releases", "costs"):
        before, after = (data["shares"][cause] for data in found)
        assert before > 0
        assert after == pytest.approx(before)


def test_the_call_changes_nothing_and_adds_one_row_without_a_try(
    falling, state: Path, without_repeat
) -> None:
    run = backtest(falling)
    ledger = ledger_path().read_bytes()
    stored = {p: p.read_bytes() for p in (state / "results").iterdir()}
    first = why_losing(run, on(300), on(359), api=calendar())
    assert ledger_path().read_bytes().startswith(ledger)
    assert {p: p.read_bytes() for p in (state / "results").iterdir()} == stored
    row = read_rows()[-1]
    assert (len(read_rows()), row["kind"], row["look"], row["variants"]) == (
        2,
        "look",
        "why_losing",
        0,
    )
    assert row["options"] == {"run": run, "from": on(299), "to": on(359)}
    second = why_losing(run, on(300), on(359), api=calendar())
    assert "Recorded as run 2; it adds no try" in first.text
    again = first.text.replace("Recorded as run 2;", "Recorded as run 3;")
    assert without_repeat(second.text) == again


def test_every_answer_says_what_it_is(falling: np.ndarray) -> None:
    run = backtest(falling)
    chosen, named = (
        why_losing(run, api=calendar()),
        why_losing(run, on(300), on(359), api=calendar()),
    )
    picked = "This stretch was chosen because the run lost in it, so it always shows a loss."
    assert picked in chosen.text and picked not in named.text
    for text in (chosen.text, named.text):
        assert text.count("The causes overlap, so the shares do not add up to 100%.") == 1
        assert "The redrawn histories use all days of the run, these too." in text
        assert LOOKS_BACK in text and SURVIVORS in text and "not after costs" in text
        assert "Dividends" not in text
        assert not set(FORBIDDEN_WORDS) & set(re.findall(r"[a-z]+", text.lower()))
        assert len(text) < 3000


def test_dividends_on_the_run_are_named(falling: np.ndarray) -> None:
    run = backtest(falling)
    row = read_rows()[run - 1]
    append_row({**row, "readings": {**row["readings"], "alphaDividends": 12.0}})
    assert "Dividends and interest are not part of any trade here." in str(
        why_losing(2, api=calendar())
    )


def test_how_common_the_fall_is(quiet: np.ndarray) -> None:
    usual = np.random.default_rng(8).normal(0.0004, 0.01, 600)
    common = why_losing(backtest(usual), api=calendar())
    told = re.search(r"In (\d+) of 100 redrawn histories as long as this run, there", common.text)
    assert told and int(told[1]) > 5
    assert "unusual for this rule" not in common.text
    # A rule that gains on most days: forty falling bars in a row do not stay together when the
    # run is redrawn in short blocks, and the gains between them make them good.
    quiet += 0.004
    quiet[300:340] = -0.02
    rare = why_losing(backtest(quiet), api=calendar())
    told = re.search(r"In (\d+) of 100 redrawn", rare.text)
    assert told and int(told[1]) <= 5
    assert "So this fall was unusual for this rule." in rare.text


def test_what_to_look_at_next_comes_from_the_table_of_checks(falling: np.ndarray) -> None:
    text = why_losing(backtest(falling), on(300), on(359), api=calendar()).text
    (check,) = [check for check in table() if check.id == "bull-or-bear"]
    assert f"To look at next: {check.code(1)} tells {check.reason}." in text


def test_digits_that_name_no_followed_idea_are_a_run_number() -> None:
    losing = backtest(np.full(100, -0.002))
    for given in (str(losing), float(losing)):
        assert f"Run {losing}: " in why_losing(given).text
    assert why_losing("99").text.startswith("There is no run 99.")
    assert why_losing("two").text.startswith("No idea is followed yet.")
