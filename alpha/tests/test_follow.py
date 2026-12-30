"""Following a saved idea on paper: `follow`, the daily `update_follows`, `followed`, `unfollow`.

Every case tests and saves an idea through the real app, lets the `lse` provider show one more day
at a time, and reads the journal file and the printed text. The bars are those of `f10`: open
100 + i, close 101 + i. Expected figures are worked out by hand beside each case.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from alpha_terminal.engine import clean
from alpha_terminal.engine.ledger import append_row, ledger_path, read_rows
from alpha_terminal.follow import follow, followed, unfollow, update_follows
from alpha_terminal.follow.book import journal as follow_journal
from alpha_terminal.follow.replay import replay
from alpha_terminal.follow.show import usual_range
from alpha_terminal.follow.table import follows_frame
from alpha_terminal.follow_health import health
from alpha_terminal.ideas.saved import save_idea
from alpha_terminal.launcher import build_app
from alpha_terminal.markets import bars as home_bars
from alpha_terminal.reports.words import FORBIDDEN_WORDS
from alpha_terminal.setup_lab import setup_lab
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient
from lse_terminal.providers import userdata

NAME = "Turn of the month on SPY"
OPEN = 'trades = [{"entry_i": 2, "exit_i": len(df) - 1}]'  # closes its open trade on the last bar
# Leaves at the open of bar 7, once that bar is there.
LEAVES = 'trades = [{"entry_i": 2, "exit_i": min(7, len(df) - 1)}]'
FUTURE = """up = (df.close.shift(-1) > df.close).to_numpy()
trades = [{"entry_i": i, "exit_i": i + 1} for i in range(1, len(df) - 1) if up[i]]"""
RULE = "def rule(df):\n    return pd.Series(np.arange(len(df)) == 3)"


class Bars:
    """The `lse` provider: the first `shown` bars of a frame that a test may change."""

    name = "lse"

    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame, self.first, self.shown = frame, 0, 5
        self.gone: set[int] = set()  # the bars that the source does not send now

    def configured(self) -> bool:
        return True

    def candles(self, symbol: str, timeframe: str, **kwargs: object) -> pd.DataFrame:
        if symbol == "GONE":
            raise ValueError("no such market")
        sent = self.frame.iloc[self.first : self.shown]
        return sent.drop(index=[i for i in self.gone if i in sent.index]).reset_index(drop=True)


@pytest.fixture(autouse=True)
def _own_state(state: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clean, "lookup", lambda symbol: "crypto")


@pytest.fixture
def bars(f10: Callable[..., pd.DataFrame]) -> Bars:
    return Bars(f10())


@pytest.fixture
def client(bars: Bars) -> TestClient:
    app = build_app()
    app.state.registry.register(bars)
    return TestClient(app, base_url="http://127.0.0.1")


@pytest.fixture
def api(client: TestClient) -> TerminalApi:
    return TerminalApi(client=client)


Save = Callable[..., int]


@pytest.fixture
def save(client: TestClient, api: TerminalApi) -> Save:
    """Test a script through the app and save the run; its number in the ledger."""

    def make(
        script: str = OPEN, name: str = NAME, path: str = "", frame: str = "1d", **options: object
    ) -> int:
        body = {"provider": "lse", "symbol": "BTC/USD", "timeframe": frame, "script": script}
        extra = {"params": {"fast": "2,3"}} if path == "/walkforward" else {}
        client.post(f"/api/backtest{path}", json={**body, "options": options, **extra})
        run = read_rows()[-1]["run_index"]
        save_idea(name, run=run, api=api)
        return run

    return make


def journal(state: Path) -> Path:
    return state / "follow" / "journal.jsonl"


def lines(state: Path, kind: str | None = None) -> list[dict]:
    rows = [json.loads(line) for line in journal(state).read_text().splitlines()]
    return [row for row in rows if kind in (None, row["type"])]


def grow(bars: Bars, api: TerminalApi, days: int) -> None:
    for _ in range(days):
        bars.shown += 1
        assert update_follows(api)


# --- one line a day ------------------------------------------------------------------------------


def test_each_new_day_adds_one_line_and_the_same_day_adds_none(
    save: Save, bars: Bars, api: TerminalApi, state: Path
) -> None:
    save()
    said = follow(NAME, api=api)
    assert "2020-01-05" in said and "commission 0.10% a side" in said
    update_follows(api)
    assert lines(state, "day") == []
    grow(bars, api, 3)
    before = journal(state).read_bytes()
    update_follows(api)
    assert journal(state).read_bytes() == before
    assert [row["day"] for row in lines(state, "day")] == ["2020-01-06", "2020-01-07", "2020-01-08"]
    assert len(lines(state)) == 4


def test_an_open_trade_is_seen_and_its_figures_are_after_costs(
    save: Save, bars: Bars, api: TerminalApi, state: Path
) -> None:
    save(LEAVES)
    follow(NAME, api=api)
    grow(bars, api, 3)
    found = lines(state, "day")
    assert [row["position"] for row in found] == ["long", "long", "none"]
    # 100,000 buys 100,000 / 102 at the open of bar 2 for a fee of 100, so the equity at a close is
    # 99,900 + (close - 102) * 100,000 / 102. Closes: 105 (the start), 106, 107. Bar 7 leaves at its
    # open of 107 and pays 107 * 100,000 / 102 * 0.1% = 104.901961.
    equity = [102841.176471, 103821.568627, 104801.960784, 104697.058824]
    wanted = [b / a - 1 for a, b in zip(equity, equity[1:], strict=False)]
    assert [row["return"] for row in found] == pytest.approx(wanted, abs=1e-10)
    assert [row["equity"] for row in found] == pytest.approx(
        [value / equity[0] for value in equity[1:]], abs=1e-10
    )


def test_a_short_trade_is_a_short_position(
    save: Save, bars: Bars, api: TerminalApi, state: Path
) -> None:
    save('trades = [{"entry_i": 2, "exit_i": len(df) - 1, "dir": "short"}]')
    follow(NAME, api=api)
    grow(bars, api, 1)
    (row,) = lines(state, "day")
    assert row["position"] == "short"
    assert row["return"] < 0


def test_a_follow_that_holds_the_old_name_of_a_moved_module_goes_on(
    save: Save, bars: Bars, api: TerminalApi, state: Path
) -> None:
    text = """from alpha_terminal.ideas.steps import in_out
from alpha_terminal.{place}.us_calendar import next_session
trades = in_out(next_session(df).day_of_week == 0)"""
    for name, place in (("old", "research"), ("new", "markets")):
        save(text.format(place=place), name)
        assert "2020-01-05" in follow(name, api=api)
    grow(bars, api, 4)
    old, new = lines(state, "start")
    assert (old["script"], new["script"]) == (
        text.format(place="research"),
        text.format(place="markets"),
    )
    days = [
        [(row["day"], row["position"], row["return"]) for row in lines(state, "day")
         if row["follow"] == start["follow"]]
        for start in (old, new)
    ]  # fmt: skip
    assert days[0] == days[1]
    assert [position for _, position, _ in days[0]] == ["long", "none", "none", "none"]


def test_missed_days_are_filled_in_order_and_each_sees_no_later_bar(
    save: Save, bars: Bars, api: TerminalApi, state: Path
) -> None:
    """The script writes down how many bars it saw, as the size of its position."""
    save('trades = [{"entry_i": 2, "exit_i": len(df) - 1, "qty": len(df)}]')
    follow(NAME, api=api)
    bars.shown += 3
    update_follows(api)
    found = lines(state, "day")
    assert [row["day"] for row in found] == ["2020-01-06", "2020-01-07", "2020-01-08"]
    # Six bars and the added one: 7 units that gain 1 each. The fee and the gain so far (3 a unit)
    # are in the equity of the day before.
    assert found[0]["return"] == pytest.approx(7 / (100_000 - 7 * 102 * 0.001 + 7 * 3))
    assert found[1]["return"] == pytest.approx(8 / (100_000 - 8 * 102 * 0.001 + 8 * 4))


@pytest.mark.parametrize(("market", "after"), [("stock", "2020-01-06"), ("crypto", "2020-01-04")])
def test_the_added_bar_is_the_next_day_the_market_trades_and_is_never_stored(
    save: Save,
    bars: Bars,
    api: TerminalApi,
    state: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    market: str,
    after: str,
) -> None:
    monkeypatch.setattr(clean, "lookup", lambda symbol: market)
    seen = tmp_path / "seen"
    save(f"open({str(seen)!r}, 'w').write(df.tail(2).to_json(orient='records')); trades = []")
    bars.shown = 2
    follow(NAME, api=api)
    grow(bars, api, 1)  # Friday 2020-01-03
    real, added = json.loads(seen.read_text())
    assert added["ts"] == pd.Timestamp(after).timestamp()
    assert [added[k] for k in ("open", "high", "low", "close")] == [real["close"]] * 4
    assert added["volume"] == 0
    assert [row["day"] for row in lines(state, "day")] == ["2020-01-03"]


@pytest.mark.parametrize(
    ("market", "last", "after"),
    [("etf", "2026-11-25", "2026-11-27"), ("forex", "2026-12-04", "2026-12-06")],
)
def test_the_added_bar_passes_over_closed_days_and_the_day_keeps_its_figures(
    save: Save,
    bars: Bars,
    api: TerminalApi,
    state: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    market: str,
    last: str,
    after: str,
) -> None:
    monkeypatch.setattr(clean, "lookup", lambda symbol: market)
    days = pd.bdate_range(end=last, periods=10)
    bars.frame["ts"] = days.as_unit("s").asi8
    seen = tmp_path / "seen"
    save(f"open({str(seen)!r}, 'w').write(df.tail(2).to_json(orient='records')); {OPEN}")
    bars.shown = 9
    follow(NAME, api=api)
    grow(bars, api, 1)
    (row,) = lines(state, "day")
    assert (row["day"], row["position"]) == (last, "long")
    # 100,000 / 102 units bought at 102 for a fee of 100; the close goes from 109 to 110.
    units = 100_000 / 102
    assert row["return"] == pytest.approx(units / (100_000 - 100 + units * 7), abs=1e-10)
    real, added = json.loads(seen.read_text())
    assert real["ts"] == pd.Timestamp(last).timestamp()
    assert added["ts"] == pd.Timestamp(after).timestamp()


def test_a_weekend_stub_bar_of_a_stock_is_no_day_when_the_class_is_not_known_later(
    save: Save, bars: Bars, api: TerminalApi, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(clean, "lookup", lambda symbol: "stock")
    save("trades = []")
    bars.shown = 3  # Friday 2020-01-03
    follow(NAME, api=api)
    monkeypatch.setattr(clean, "lookup", lambda symbol: None)
    grow(bars, api, 3)
    assert [row["day"] for row in lines(state, "day")] == ["2020-01-06"]


@pytest.mark.parametrize("later", ["etf", None])
def test_a_written_day_on_which_the_exchange_was_closed_leaves_with_one_line(
    save: Save,
    bars: Bars,
    api: TerminalApi,
    state: Path,
    monkeypatch: pytest.MonkeyPatch,
    later: str | None,
) -> None:
    days = pd.bdate_range("2025-08-25", periods=10)  # the sixth is Labor Day, 2025-09-01
    bars.frame["ts"] = days.as_unit("s").asi8
    bars.frame.loc[5, ["open", "high", "low", "close"]] = bars.frame.loc[4, "close"]
    monkeypatch.setattr(clean, "lookup", lambda symbol: "etf")
    with monkeypatch.context() as before:  # the cleaner as it was
        for module in (home_bars, clean):
            before.setattr(module, "closed_weekdays", lambda days: np.zeros(len(days), dtype=bool))
        save()
        follow(NAME, api=api)
        grow(bars, api, 1)
    assert [row["day"] for row in lines(state, "day")] == ["2025-09-01"]
    old = journal(state).read_bytes()

    monkeypatch.setattr(clean, "lookup", lambda symbol: later)
    grow(bars, api, 2)
    assert journal(state).read_bytes().startswith(old)
    assert [row["day"] for row in lines(state, "day")[1:]] == ["2025-09-02", "2025-09-03"]
    (changed,) = lines(state, "changed")
    assert (changed["day"], changed["now"]["position"]) == ("2025-09-01", "no bar")
    assert lines(state, "error") == []
    whole = journal(state).read_bytes()
    update_follows(api)
    assert journal(state).read_bytes() == whole


def test_the_kept_first_days_lose_a_day_on_which_the_exchange_was_closed(
    save: Save, bars: Bars, api: TerminalApi, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    days = pd.bdate_range("2025-08-28", periods=10)  # the third is Labor Day, 2025-09-01
    bars.frame["ts"] = days.as_unit("s").asi8
    monkeypatch.setattr(clean, "lookup", lambda symbol: "etf")
    with monkeypatch.context() as before:  # the cleaner as it was, so the copy holds the day
        for module in (home_bars, clean):
            before.setattr(module, "closed_weekdays", lambda days: np.zeros(len(days), dtype=bool))
        seen = f"(df.ts == {int(days[2].timestamp())}).any()"
        save(f'trades = [{{"entry_i": 1, "exit_i": len(df) - 1}}] if {seen} else []')
        follow(NAME, api=api)
    bars.first = 3  # LSE's history lost the first days
    grow(bars, api, 1)
    (row,) = lines(state, "day")
    assert (row["day"], row["position"]) == ("2025-09-04", "none")


def test_the_ledger_keeps_its_rows_and_a_run_with_an_end_still_gets_new_days(
    save: Save, bars: Bars, api: TerminalApi, state: Path
) -> None:
    save(to="2020-01-04")
    follow(NAME, api=api)
    before = read_rows()
    grow(bars, api, 2)
    assert read_rows() == before
    assert len(lines(state, "day")) == 2


def test_a_script_reads_my_data_files_under_both_names(
    save: Save, bars: Bars, api: TerminalApi, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    side = state.parent / "side.csv"
    side.write_text("ts,value\n1577836800,4\n")
    monkeypatch.setattr(userdata, "load_manifest", lambda: {"ALT:SENT": {"file": str(side)}})
    save('n = int(data["ALT:SENT"].value[0] + data["alt_sent"].value[0]); trades = [][:n]')
    follow(NAME, api=api)
    grow(bars, api, 1)
    assert [row["position"] for row in lines(state, "day")] == ["none"]


# --- the history changes -------------------------------------------------------------------------


def test_a_changed_past_bar_adds_one_line_and_leaves_the_old_one(
    save: Save, bars: Bars, api: TerminalApi, state: Path
) -> None:
    save()
    follow(NAME, api=api)
    grow(bars, api, 2)
    before = journal(state).read_bytes()
    bars.frame.loc[5, "close"] = 105.5  # 2020-01-06
    said = update_follows(api)
    after = journal(state).read_bytes()
    assert after.startswith(before)
    changed = lines(state, "changed")
    assert [row["day"] for row in changed] == ["2020-01-06", "2020-01-07"]  # the next day starts
    old = lines(state, "day")[0]
    assert changed[0]["was"] == {"position": "long", "return": old["return"]}
    assert changed[0]["now"]["return"] == pytest.approx(old["return"] / 2)  # up 0.5 and not 1
    assert any("2020-01-06" in sentence for sentence in said)
    update_follows(api)
    assert journal(state).read_bytes() == after
    assert "2 days read differently later" in followed()


def test_a_script_that_reads_the_future_is_shown_by_a_changed_line(
    save: Save, bars: Bars, api: TerminalApi, state: Path
) -> None:
    save(FUTURE)
    follow(NAME, api=api)
    grow(bars, api, 2)
    (row,) = lines(state, "changed")
    assert row["day"] == "2020-01-06"
    assert (row["was"]["position"], row["now"]["position"]) == ("none", "long")


def test_the_lost_first_days_and_a_later_split_change_nothing(
    save: Save, bars: Bars, api: TerminalApi, state: Path
) -> None:
    save()
    follow(NAME, api=api)
    grow(bars, api, 1)
    bars.first = 3  # the trade began on bar 2, which the vendor no longer sends
    prices = ["open", "high", "low", "close"]
    bars.frame[prices] = bars.frame[prices] / 4
    grow(bars, api, 1)
    assert lines(state, "changed") == []
    first, second = lines(state, "day")
    assert (first["position"], second["position"]) == ("long", "long")
    assert second["return"] == pytest.approx(980.392157 / 103821.568627)


# --- a bar that comes late -----------------------------------------------------------------------

# The rule is long from bar 2 on. The start is bar 4 (2020-01-05), so bar 6 is the second paper day.
CAME_LATE = (
    "1 day came late, 2020-01-07. It and the days after it count as they read when it came, so no "
    "move is missing or counted twice."
)
GONE_NOW = "1 day has no bar any more, 2020-01-07. The days after it hold its move."
ON_NOW = "Each day counts on the prices of now, read on the bars up to that day."
ALWAYS_SHORT = 'trades = [{"entry_i": 2, "exit_i": len(df) - 1, "dir": "short"}]'
# In at the open after the first close that moved more than 2%, and in to the end.
AFTER_A_MOVE = """went = (df.close / df.close.shift(1) - 1).to_numpy()
hit = [i for i in range(1, len(df) - 1) if {test}][:1]
trades = [{{"entry_i": i + 1, "exit_i": len(df) - 1, "dir": "{side}"}} for i in hit]"""
SHORT_AFTER_A_FALL = AFTER_A_MOVE.format(test="went[i] < -0.02", side="short")
LONG_AFTER_A_RISE = AFTER_A_MOVE.format(test="went[i] > 0.02", side="long")


def follow_long(save: Save, bars: Bars, api: TerminalApi, *later: float) -> None:
    """Follow the rule after five closes of 100, without commission."""
    bars.frame = frame_of([100, 100, 100, 100, 100, *later])
    save(commission_pct=0)
    follow(NAME, api=api)


def scan(bars: Bars, api: TerminalApi, shown: int, *gone: int) -> None:
    """One scan on which the source sends the first `shown` bars but for those in `gone`."""
    bars.shown, bars.gone = shown, set(gone)
    assert update_follows(api)


def second_day_late(bars: Bars, api: TerminalApi) -> None:
    scan(bars, api, 6)
    scan(bars, api, 7, 6)
    scan(bars, api, 8, 6)
    scan(bars, api, 9)


@pytest.mark.parametrize(("last", "made", "equity"), [(110, "+10.00%", 1.10), (99, "-1.00%", 0.99)])
def test_a_day_that_comes_late_is_counted_once(
    save: Save,
    bars: Bars,
    api: TerminalApi,
    state: Path,
    monkeypatch: pytest.MonkeyPatch,
    last: float,
    made: str,
    equity: float,
) -> None:
    follow_long(save, bars, api, 100, 110, 110, last)
    second_day_late(bars, api)
    found = lines(state, "day")
    assert [row["day"][-2:] for row in found] == ["06", "08", "07", "09"]
    # The line of the late day keeps its own return; only the account does not move again.
    assert [row["return"] for row in found[:3]] == pytest.approx([0, 0.1, 0.1])
    assert [row["equity"] for row in found] == pytest.approx([1, 1.1, 1.1, equity])
    text = followed()
    assert "4 days followed" in text
    assert f"Paper return {made} (not after costs)" in text
    assert CAME_LATE in text
    monkeypatch.setattr(clean, "clock", lambda: datetime(2020, 1, 10, 1, tzinfo=UTC))
    assert f"Paper return so far {made[:-2]}%." in str(health(NAME, api=api))


@pytest.mark.parametrize("scans", [[6, 7, 8, 9], [6, 9]], ids=["each day", "missed scans"])
def test_days_written_in_order_are_all_counted_and_none_is_late(
    save: Save, bars: Bars, api: TerminalApi, state: Path, scans: list[int]
) -> None:
    follow_long(save, bars, api, 100, 110, 110, 121)
    for shown in scans:
        scan(bars, api, shown)
    assert lines(state, "day")[-1]["equity"] == pytest.approx(1.21)
    text = followed()
    assert "4 days followed" in text and "Paper return +21.00%" in text
    assert "came late" not in text


def test_two_late_days_are_counted_once(
    save: Save, bars: Bars, api: TerminalApi, state: Path
) -> None:
    follow_long(save, bars, api, 100, 110, 121, 121)
    scan(bars, api, 6)
    scan(bars, api, 9, 6, 7)
    scan(bars, api, 9)
    assert lines(state, "day")[-1]["equity"] == pytest.approx(1.21)
    text = followed()
    assert "4 days followed" in text and "Paper return +21.00%" in text
    assert (
        "2 days came late, the newest 2020-01-08. They and the days after them count as they read "
        "when they came, so no move is missing or counted twice."
    ) in text


def test_an_old_journal_with_a_late_day_is_right_without_a_rewrite(
    save: Save, bars: Bars, api: TerminalApi
) -> None:
    follow_long(save, bars, api)
    (plan,) = follow_journal().read()[0]
    written = [("06", 0.0, 1.0), ("08", 0.1, 1.1), ("07", 0.1, 1.21), ("09", 0.0, 1.21)]
    old = [
        {"type": "day", "follow": plan["follow"], "day": f"2020-01-{on}", "position": "long"}
        | {"return": made, "equity": equity}
        for on, made, equity in written
    ]
    # The scan of the late day also said that the day after it does not hold the move any more.
    was, now = ({"position": "long", "return": made} for made in (0.1, 0.0))
    old.append(
        {"type": "changed", "follow": plan["follow"], "day": "2020-01-08", "was": was, "now": now}
    )
    old = [line | {"at": "2020-01-10T00:30:00+00:00"} for line in old]
    follow_journal().add(lambda _rows: old)
    assert "Paper return +10.00%" in followed()
    (row,) = follows_frame(follow_journal().read()[0]).to_dict("records")
    assert (row["paper_pct"], row["days"]) == pytest.approx((10.0, 4))


IN_TIME = ((6,), (7,), (8,), (9,))
LATE = ((6,), (7, 6), (8, 6), (9,))
AWAY_ONCE = ((6,), (7,), (8, 6), (9,))
AWAY_FOR_GOOD = ((6,), (7,), (8, 6), (9, 6))
AWAY_AFTERWARDS = (*IN_TIME, (9, 6))
FALLS = ((50, 48.5), (48.5, 44.62), (46, 46), (46, 46))
RISES_AND_FALLS = ((100, 103), (103, 92.7), (92.7, 92.7), (92.7, 92.7))
RISES_TWICE = ((50, 50), (50, 51.5), (51.5, 54.075), (54.075, 54.075))
UP_ONCE = ((100, 100), (100, 110), (110, 110), (110, 110))
UP_AGAINST_SHORT = ((50, 50), (50, 53.5), (53.5, 53.5), (53.5, 53.5))


@pytest.mark.parametrize(
    ("script", "days", "scans", "made", "said"),
    [
        # Sold at 48.5 and worth 46 at the end: 2.5 / 48.5.
        pytest.param(SHORT_AFTER_A_FALL, FALLS, LATE, 0.0515464, CAME_LATE, id="short, late"),
        pytest.param(SHORT_AFTER_A_FALL, FALLS, IN_TIME, 0.0515464, "", id="short, in time"),
        pytest.param(LONG_AFTER_A_RISE, RISES_AND_FALLS, LATE, -0.1, CAME_LATE, id="long, late"),
        pytest.param(ALWAYS_SHORT, UP_AGAINST_SHORT, AWAY_ONCE, -0.07, CAME_LATE, id="away once"),
        pytest.param(OPEN, UP_ONCE, AWAY_FOR_GOOD, 0.1, GONE_NOW, id="away for good"),
        pytest.param(OPEN, UP_ONCE, AWAY_AFTERWARDS, 0.1, GONE_NOW, id="away afterwards"),
        pytest.param(LONG_AFTER_A_RISE, RISES_TWICE, LATE, 0.05, CAME_LATE, id="signal late"),
    ],
)
def test_the_paper_return_is_that_of_the_rule_on_the_bars_the_source_has(
    save: Save,
    bars: Bars,
    api: TerminalApi,
    state: Path,
    monkeypatch: pytest.MonkeyPatch,
    script: str,
    days: Sequence[tuple[float, float]],
    scans: Sequence[tuple[int, ...]],
    made: float,
    said: str,
) -> None:
    first = days[0][0]
    bars.frame = frame_of([*[first] * 5, *(close for _, close in days)])
    bars.frame.loc[5:, "open"] = [opened for opened, _ in days]
    ends = bars.frame[["open", "close"]]
    bars.frame["high"], bars.frame["low"] = ends.max(axis=1), ends.min(axis=1)
    save(script, commission_pct=0)
    follow(NAME, api=api)
    for shown, *gone in scans:
        scan(bars, api, shown, *gone)
    assert_paper_return(api, state, monkeypatch, made, today=10)
    text = followed()
    assert [line for line in text.splitlines() if "came late" in line or "any more" in line] == (
        [said] if said else []
    )
    # The figures of those days are not what was written first.
    assert "read differently later" not in text


def assert_paper_return(
    api: TerminalApi, state: Path, monkeypatch: pytest.MonkeyPatch, made: float, today: int
) -> None:
    """The same figure in the text, on Home, in `health` and in the last line of the journal."""
    assert f"Paper return {made:+.2%} (not after costs)" in followed()
    (row,) = follows_frame(follow_journal().read()[0]).to_dict("records")
    assert row["paper_pct"] == pytest.approx(made * 100, abs=1e-4)
    assert lines(state, "day")[-1]["equity"] == pytest.approx(1 + made, abs=1e-6)
    monkeypatch.setattr(clean, "clock", lambda: datetime(2020, 1, today, 1, tzinfo=UTC))
    assert f"Paper return so far {made:+.1%}." in str(health(NAME, api=api))


def test_a_corrected_close_between_two_days_leaves_the_whole_move_as_it_was(
    save: Save, bars: Bars, api: TerminalApi, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    follow_long(save, bars, api, 100, 110, 110, 121, 121)
    for shown in (6, 7, 8, 9):
        scan(bars, api, shown)
    bars.frame.loc[6, "close"] = 113.3
    scan(bars, api, 10)
    assert [row["day"][-2:] for row in lines(state, "changed")] == ["07", "08"]
    assert_paper_return(api, state, monkeypatch, 0.21, today=11)
    text = followed()
    assert f"2 days read differently later, the newest 2020-01-08: {OLD_REASON}. {ON_NOW}" in text
    assert "written first" not in text
    assert "came late" not in text and "any more" not in text


def test_a_price_corrected_before_a_late_bar_is_counted_once_and_is_still_named(
    save: Save, bars: Bars, api: TerminalApi
) -> None:
    follow_long(save, bars, api, 110, 110, 121, 121)
    scan(bars, api, 6)
    bars.frame.loc[5, "close"] = 105
    scan(bars, api, 8, 6)
    scan(bars, api, 9)
    text = followed()
    assert "Paper return +21.00%" in text  # the market went from 100 to 121
    assert "1 day read differently later, the newest 2020-01-06" in text
    assert CAME_LATE in text


# Each scan: the price up to the start, then the closes after it as the source sends them on that
# day. None is a day without a bar.
ONE_WRONG = ((100, 100), (100, 100, 110), (100, 100, 100, 110))
ONE_WRONG_SHORT = ((100, 100), (100, 100, 90), (100, 100, 100, 90))
A_LITTLE_WRONG = ((100, 100), (100, 100, 101), (100, 100, 102, 103))
WRONG_THEN_LATE = ((100, 110), (100, 110, None, 110), (100, 100, 105, 110))
WRONG_THEN_LATE_FALL = ((100, 90), (100, 90, None, 90), (100, 100, 95, 90))
SPLIT_LATE = ((99, 99), (99, 99, 33), (33, 33, 33, 33))
# A trade of one day, written two bars later and only when that day rose.
WRITTEN_AFTERWARDS = """n, c = len(df), df.close
trades = [{"entry_i": i, "exit_i": i + 1} for i in range(2, n - 3) if c[i] > 1.02 * c[i-1]]"""
STEPS = (100, 100, 100, 105, 105, 110, 110, 116, 116, 116)
STEPS_IN_TIME = tuple(STEPS[:shown] for shown in range(2, 11))
STEPS_LATE = tuple(
    (*sent[:2], None, *sent[3:]) if 3 <= len(sent) < 6 else sent for sent in STEPS_IN_TIME
)


def send(bars: Bars, api: TerminalApi, sent: Sequence[float | None]) -> None:
    """One scan on which the source sends these closes, the first one for all bars to the start."""
    closes = [sent[0]] * 5
    for close in sent[1:]:
        closes.append(closes[-1] if close is None else close)
    bars.frame = frame_of(closes)
    scan(bars, api, len(closes), *(4 + on for on, close in enumerate(sent) if close is None))


@pytest.mark.parametrize(
    ("script", "scans", "made"),
    [
        pytest.param(OPEN, ONE_WRONG, 0.10, id="long, one close corrected"),
        pytest.param(ALWAYS_SHORT, ONE_WRONG_SHORT, 0.10, id="short, one close corrected"),
        pytest.param(OPEN, A_LITTLE_WRONG, 0.03, id="a little wrong"),
        pytest.param(OPEN, WRONG_THEN_LATE, 0.10, id="corrected with a late bar"),
        pytest.param(OPEN, WRONG_THEN_LATE_FALL, -0.10, id="corrected with a late bar, a fall"),
        pytest.param(OPEN, SPLIT_LATE, 0.0, id="a split adjusted one scan late"),
        pytest.param(WRITTEN_AFTERWARDS, STEPS_LATE, 0.0, id="written afterwards, a late bar"),
        pytest.param(WRITTEN_AFTERWARDS, STEPS_IN_TIME, 0.0, id="written afterwards"),
    ],
)
def test_the_paper_return_is_read_on_one_set_of_prices_and_never_on_later_bars(
    save: Save,
    bars: Bars,
    api: TerminalApi,
    state: Path,
    monkeypatch: pytest.MonkeyPatch,
    script: str,
    scans: Sequence[Sequence[float | None]],
    made: float,
) -> None:
    bars.frame = frame_of([scans[0][0]] * 5)
    save(script, commission_pct=0)
    follow(NAME, api=api)
    for sent in scans:
        send(bars, api, sent)
    assert_paper_return(api, state, monkeypatch, made, today=5 + len(scans[-1]))


def test_a_trade_written_afterwards_keeps_its_own_reason_beside_a_late_bar(
    save: Save, bars: Bars, api: TerminalApi
) -> None:
    bars.frame = frame_of([100] * 5)
    save(WRITTEN_AFTERWARDS, commission_pct=0)
    follow(NAME, api=api)
    for sent in STEPS_LATE[:5]:
        send(bars, api, sent)
    text = followed()
    # The scan that brings 2020-01-07 is also the first that reads the rise of 2020-01-08.
    assert CAME_LATE in text
    assert f"1 day read differently later, the newest 2020-01-08: {NOT_CHECKED}. {ON_NOW}" in text


def test_a_day_corrected_again_after_a_late_bar_is_named(
    save: Save, bars: Bars, api: TerminalApi
) -> None:
    follow_long(save, bars, api)
    for sent in (*WRONG_THEN_LATE, (100, 100, 105, 120, 120)):
        send(bars, api, sent)
    text = followed()
    assert "Paper return +20.00%" in text
    assert f"2 days read differently later, the newest 2020-01-08: {OLD_REASON}. {ON_NOW}" in text


def test_an_old_corrected_close_counts_as_written_and_the_page_says_so(
    save: Save, bars: Bars, api: TerminalApi, state: Path
) -> None:
    follow_long(save, bars, api)
    (plan,) = follow_journal().read()[0]
    own = {"follow": plan["follow"], "day": "2020-01-06"}
    was, now = ({"position": "long", "return": made} for made in (0.1, 0.0))
    old = [{"type": "day", **own, **was, "equity": 1.1}]
    old.append({"type": "changed", **own, "was": was, "now": now})
    follow_journal().add(lambda _rows: old)
    before = journal(state).read_bytes()
    text = followed()
    assert "Paper return +10.00%" in text
    assert "1 day read differently later, the newest 2020-01-06" in text
    assert "1 of these days counts as first written" in text and ON_NOW not in text
    # The next correction of that day is read on the bars of then.
    send(bars, api, (100, 105, 105))
    assert journal(state).read_bytes().startswith(before)
    text = followed()
    assert "Paper return +5.00%" in text
    assert ON_NOW in text and "as first written" not in text


def test_two_days_that_went_away_are_named_together(
    save: Save, bars: Bars, api: TerminalApi
) -> None:
    follow_long(save, bars, api, 100, 110, 121, 121)
    for shown in (6, 7, 8):
        scan(bars, api, shown)
    scan(bars, api, 9, 6, 7)
    text = followed()
    assert "Paper return +21.00%" in text
    assert (
        "2 days have no bar any more, the newest 2020-01-08. The days after them hold their moves."
    ) in text


# --- a script that writes a trade only after it ended --------------------------------------------

# In when the close is above its 3-day average, out when it is below, each at the next open.
AT_THE_EXIT = """mean, trades, entry = df.close.rolling(3).mean(), [], None
for i in range(len(df) - 1):
    if entry is None and df.close[i] > mean[i]:
        entry = i + 1
    elif entry is not None and df.close[i] < mean[i]:
        trades.append({"entry_i": entry, "exit_i": i + 1})
        entry = None
"""
CLOSES_THE_OPEN = 'if entry is not None: trades.append({"entry_i": entry, "exit_i": len(df) - 1})'
CLOSES = [10, 10, 10, 12, 13, 14, 9, 9, 9]
WRITES_LATE = (
    "This script writes a trade only after it ended, so an open trade is not seen on paper."
)
ADD_THIS = (
    "Add at its end: when a trade is still open, close it on the last bar. "
    "Test it, save that run and follow it."
)
NOT_KNOWN = "Position now: not known. The script writes a trade only after it ended."
FINISHED_ONLY = "Finished trades only, and not all of their days."
OLD_REASON = "LSE changed its history, or the script reads later bars"
NEW_REASON = "the script wrote this trade only after it ended"


def on_closes(bars: Bars, *later: float) -> None:
    """The nine closes and the later ones."""
    bars.frame, bars.shown = frame_of([*CLOSES, *later]), len(CLOSES)


def frame_of(closes: Sequence[float]) -> pd.DataFrame:
    """Daily bars from 2020-01-01 on; each opens at the close before it."""
    close = np.array(closes, dtype="float64")
    opened = np.r_[close[0], close[:-1]]
    return pd.DataFrame(
        {
            "ts": 1577836800 + np.arange(len(close)) * 86400,
            "open": opened,
            "high": np.maximum(opened, close),
            "low": np.minimum(opened, close),
            "close": close,
            "volume": 1000.0,
        }
    )


def test_a_script_that_hides_its_open_trade_is_said_and_never_reads_none(
    save: Save, bars: Bars, api: TerminalApi, state: Path
) -> None:
    on_closes(bars, 12, 13)
    save(AT_THE_EXIT)
    ledger = read_rows()
    said = follow(NAME, api=api)
    assert "is followed on paper after 2020-01-09" in said
    assert f"{WRITES_LATE} {ADD_THIS}" in said
    first = journal(state).read_bytes()
    # The close of 12 is above its average of 10, so the trade is open from the bar of the 13 on.
    grow(bars, api, 2)
    text = followed()
    assert NOT_KNOWN in text
    assert f"Paper return +0.00% after costs. {FINISHED_ONLY}" in text
    assert "Position now: none" not in text
    assert journal(state).read_bytes().startswith(first)  # later bars leave the finding as it was
    assert read_rows() == ledger


def test_a_script_that_closes_its_open_trade_on_the_last_bar_is_not_flagged(
    save: Save, bars: Bars, api: TerminalApi, state: Path
) -> None:
    on_closes(bars, 12, 13)
    save(AT_THE_EXIT + CLOSES_THE_OPEN)
    said = follow(NAME, api=api)
    assert "is followed on paper" in said and WRITES_LATE not in said
    grow(bars, api, 2)
    text = followed()
    assert "Position now: long (after the close of 2020-01-11)." in text
    assert FINISHED_ONLY not in text


def test_a_challenger_that_hides_its_open_trade_is_said_too(
    save: Save, bars: Bars, api: TerminalApi
) -> None:
    on_closes(bars)
    late = save(AT_THE_EXIT)
    save(AT_THE_EXIT + CLOSES_THE_OPEN)
    assert WRITES_LATE in follow(NAME, challenger=late, api=api)


@pytest.mark.parametrize(
    "script",
    [
        "trades = []",
        'trades = [{"entry_i": 3, "exit_i": 4}]',  # held for one bar
        # The rerun up to the entry sees too few bars for this script; the follow starts anyway.
        "assert len(df) > 6\n" + AT_THE_EXIT,
    ],
)
def test_where_nothing_could_be_checked_nothing_is_said(
    save: Save, bars: Bars, api: TerminalApi, state: Path, script: str
) -> None:
    on_closes(bars, 12)
    save(script)
    said = follow(NAME, api=api)
    assert "is followed on paper" in said and WRITES_LATE not in said
    assert "hides_open" not in lines(state, "start")[0]
    grow(bars, api, 1)
    assert "Position now: none (after the close of 2020-01-10)." in followed()


@pytest.mark.parametrize(
    ("last_line", "hidden"), [("trades = trades if len(df) > 4 else []", True), ("", False)]
)
def test_a_trade_from_the_first_bar_of_a_later_start_is_checked(
    save: Save, bars: Bars, api: TerminalApi, last_line: str, hidden: bool
) -> None:
    """The run starts on bar 2, so the script sees seven bars and enters on its first one."""
    on_closes(bars)
    script = f'trades = [{{"entry_i": 0, "exit_i": min(4, len(df) - 1)}}]\n{last_line}'
    save(script, **{"from": "2020-01-03"})
    said = follow(NAME, api=api)
    assert "is followed on paper" in said
    assert (WRITES_LATE in said) is hidden


def test_a_day_of_a_trade_written_later_has_its_own_reason(
    save: Save, bars: Bars, api: TerminalApi, state: Path
) -> None:
    on_closes(bars, 12, 13, 14, 9)
    save(AT_THE_EXIT)
    follow(NAME, api=api)
    grow(bars, api, 3)
    assert lines(state, "changed") == []
    bars.shown += 1
    said = " ".join(update_follows(api))  # the close of 9 is below its average of 12
    changed = lines(state, "changed")
    assert [row["day"] for row in changed] == ["2020-01-11", "2020-01-12"]
    text = followed()
    assert f"2 days read differently later, the newest 2020-01-12: {NEW_REASON}." in text
    assert NEW_REASON in said
    assert OLD_REASON not in said + text


# In for two bars after a close below the low of the seven days before.
DIP = "(df.close < df.low.rolling(7).min().shift(1)).to_numpy()"
BUYS_THE_DIP = f"""dip, last = {DIP}, len(df) - 1
trades = [{{"entry_i": i + 1, "exit_i": min(i + 3, last)}} for i in range(last) if dip[i]]"""
NOT_CHECKED = (
    "LSE changed its history, the script reads later bars, or it wrote this trade only after it "
    "ended"
)


@pytest.mark.parametrize(
    ("dip", "hides", "reason"), [(98, False, OLD_REASON), (100, None, NOT_CHECKED)]
)
def test_an_old_close_that_the_source_corrected_gets_a_reason_that_was_checked(
    save: Save,
    bars: Bars,
    api: TerminalApi,
    state: Path,
    dip: float,
    hides: bool | None,
    reason: str,
) -> None:
    # With the dip there is a trade before the start, so the start could check the script.
    bars.frame, bars.shown = frame_of([100] * 8 + [dip] + [100] * 11), 16
    save(BUYS_THE_DIP, commission_pct=0)
    follow(NAME, api=api)
    assert lines(state, "start")[0].get("hides_open") is hides
    grow(bars, api, 4)
    assert {row["position"] for row in lines(state, "day")} == {"none"}
    bars.frame.loc[16, "close"] = 95  # 2020-01-17, the first paper day: in on the 18th and 19th
    said = " ".join(update_follows(api))
    assert f"2 written days now read differently, the first 2020-01-18: {reason}." in said
    text = followed()
    assert f"2 days read differently later, the newest 2020-01-19: {reason}." in text
    if hides is False:
        assert NEW_REASON not in said + text


def test_a_changed_day_of_a_setup_is_never_a_trade_written_late(
    setup: Callable[..., None], bars: Bars, api: TerminalApi, state: Path
) -> None:
    bars.frame, bars.shown = frame_of([100] * 18), 16
    setup(f"def rule(df):\n    return {DIP}")
    assert "held for 2 bars" in follow(NAME, hold=2, api=api)
    grow(bars, api, 2)
    bars.frame.loc[16, "close"] = 95
    said = " ".join(update_follows(api))
    (row,) = lines(state, "changed")
    assert (row["was"]["position"], row["now"]["position"]) == ("none", "long")
    assert f"1 written day now reads differently, on 2020-01-18: {OLD_REASON}." in said
    assert f"1 day read differently later, the newest 2020-01-18: {OLD_REASON}." in followed()


def test_a_changed_return_with_the_same_position_keeps_the_old_reason(
    save: Save, bars: Bars, api: TerminalApi
) -> None:
    save()
    follow(NAME, api=api)
    grow(bars, api, 2)
    bars.frame.loc[5, "close"] = 105.5
    said = " ".join(update_follows(api))
    text = followed()
    assert OLD_REASON in said and OLD_REASON in text
    assert NEW_REASON not in said + text


# --- the chain -----------------------------------------------------------------------------------


@pytest.mark.parametrize("number", [1, 3, 4])
@pytest.mark.parametrize("unreadable", [False, True])
def test_a_changed_character_is_reported_with_its_own_line(
    save: Save, bars: Bars, api: TerminalApi, state: Path, number: int, unreadable: bool
) -> None:
    save()
    follow(NAME, api=api)
    grow(bars, api, 3)
    assert "was changed" not in followed()
    rows = journal(state).read_bytes().split(b"\n")
    old = b'{"' if unreadable else b'"at":"2'
    assert old in rows[number - 1]
    rows[number - 1] = rows[number - 1].replace(old, b'["' if unreadable else b'"at":"3', 1)
    journal(state).write_bytes(b"\n".join(rows))
    said = followed()
    assert f"Line {number} of the follow journal" in said
    assert said.count("of the follow journal") == 1


def test_a_removed_line_is_reported(save: Save, bars: Bars, api: TerminalApi, state: Path) -> None:
    save()
    follow(NAME, api=api)
    grow(bars, api, 3)
    rows = journal(state).read_bytes().splitlines(keepends=True)
    journal(state).write_bytes(b"".join([*rows[:2], *rows[3:]]))
    assert "Line 3 of the follow journal does not follow line 2" in followed()


def test_a_day_cut_from_the_end_is_said_and_written_again(
    save: Save, bars: Bars, api: TerminalApi, state: Path
) -> None:
    save()
    follow(NAME, api=api)
    grow(bars, api, 3)
    rows = journal(state).read_bytes().splitlines(keepends=True)
    old = lines(state, "day")[-1]
    journal(state).write_bytes(b"".join(rows[:-1]))
    bars.frame.loc[bars.shown - 1, "close"] += 0.5
    cut = "1 line was cut from the end of the follow journal after line 3."
    assert cut in update_follows(api)
    assert followed().count(cut) == 1
    new = lines(state, "day")[-1]
    assert new["day"] == old["day"] == "2020-01-08"
    assert new["return"] > old["return"]
    assert cut in update_follows(api)


def test_each_line_carries_the_hash_of_the_line_before_and_its_own(
    save: Save, bars: Bars, api: TerminalApi, state: Path
) -> None:
    save()
    follow(NAME, api=api)
    grow(bars, api, 1)
    first, second = journal(state).read_bytes().splitlines()
    row = json.loads(second)
    assert row["prev"] == hashlib.sha256(first).hexdigest()
    own = row.pop("sha256")
    text = json.dumps(row, sort_keys=True, separators=(",", ":"))
    assert own == hashlib.sha256(text.encode()).hexdigest()


UPDATE = """import sys, time
import pandas as pd
from datetime import UTC, datetime
from alpha_terminal.engine import clean
from alpha_terminal.follow import book
clean.lookup = lambda symbol: "crypto"
frame = pd.read_csv(sys.argv[1])
def raw(*_a, **_k):
    # Both processes have read the journal before either one writes.
    open(sys.argv[2], "w").close()
    end = time.monotonic() + 60
    while not __import__("os").path.exists(sys.argv[3]) and time.monotonic() < end:
        time.sleep(0.01)
    return frame
book.read_bars = raw
book.update_follows(None)
"""


def test_two_processes_at_once_write_each_day_once(
    save: Save, bars: Bars, api: TerminalApi, state: Path, tmp_path: Path
) -> None:
    save()
    follow(NAME, api=api)
    bars.frame.to_csv(tmp_path / "bars.csv", index=False)
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    both = [
        subprocess.Popen([sys.executable, "-c", UPDATE, str(tmp_path / "bars.csv"), *flags])
        for flags in ((a, b), (b, a))
    ]
    assert [process.wait(timeout=120) for process in both] == [0, 0]
    assert [row["day"][-2:] for row in lines(state, "day")] == ["06", "07", "08", "09", "10"]
    assert "of the follow journal" not in followed()


# --- a Setup Lab idea ----------------------------------------------------------------------------


@pytest.fixture
def setup(bars: Bars, api: TerminalApi) -> Callable[..., None]:
    def make(code: str = RULE, warmup: int = 0) -> None:
        space: dict = {"pd": pd, "np": np}
        exec(code, space)
        frame = bars.candles("BTC/USD", "1d")
        setup_lab(frame, space["rule"], symbol="BTC/USD", warmup=warmup, horizons=(1,))
        save_idea(NAME, run=read_rows()[-1]["run_index"], code=code, api=api)

    return make


def test_a_setup_enters_at_the_next_open_and_leaves_at_the_close_of_match_plus_hold(
    setup: Callable[..., None], bars: Bars, api: TerminalApi, state: Path
) -> None:
    setup()
    assert "held for 3 bars" in follow(NAME, hold=3, api=api)
    grow(bars, api, 3)
    found = lines(state, "day")
    # The match is bar 3: in at the open of bar 4 (104), out at the close of bar 6 (107).
    assert [row["position"] for row in found] == ["long", "none", "none"]
    # qty = 100,000 / 104; equity at the closes 105 and 106 is 99,900 + (close - 104) * qty; the
    # last one also pays 107 * qty * 0.1%.
    qty = 961.538462
    equity = [99_900 + qty, 99_900 + 2 * qty, 99_900 + 3 * qty - 102.884615]
    wanted = [equity[1] / equity[0] - 1, equity[2] / equity[1] - 1, 0.0]
    assert [row["return"] for row in found] == pytest.approx(wanted, abs=1e-9)


@pytest.mark.parametrize("older", [False, True])
def test_a_setup_on_the_owners_file_is_refused_as_a_script_is(
    setup: Callable[..., None], bars: Bars, api: TerminalApi, state: Path, older: bool
) -> None:
    kept = bars.frame
    bars.frame = kept.copy()
    line = "Data: My Data file 'BTC/USD', a local file and not LSE market data."
    bars.frame.attrs["note"] = f"{line} Dropped 1 unfinished bar."
    setup()
    if older:  # a row of before `data_source` holds the sentence in its notes alone
        path = state / "ledger" / "runs.jsonl"
        row = json.loads(path.read_text())
        assert row.pop("data_source") == line.removeprefix("Data: ").rstrip(".")
        path.write_text(json.dumps(row) + "\n")
    assert "This run is on a My Data file, which gets no new bars." in follow(NAME, api=api)
    assert not journal(state).exists()
    bars.frame = kept
    setup()
    assert "held for 3 bars" in follow(NAME, hold=3, api=api)


def test_a_match_inside_an_open_trade_or_the_warmup_is_left_out(
    setup: Callable[..., None], bars: Bars, api: TerminalApi, state: Path
) -> None:
    days = 40
    opened = 100.0 + np.arange(days)
    bars.frame = pd.DataFrame(
        {
            "ts": 1577836800 + np.arange(days) * 86400,
            "open": opened,
            "high": opened + 2,
            "low": opened - 2,
            "close": opened + 1,
            "volume": 1000.0,
        }
    )
    # Bar 1 is inside the warmup. Bar 22 is a separate match while the trade of bar 5 is open.
    setup("def rule(df):\n    return np.isin(np.arange(len(df)), [1, 5, 22])", warmup=3)
    follow(NAME, hold=20, api=api)
    bars.shown = days
    update_follows(api)
    held = [row["day"] for row in lines(state, "day") if row["position"] == "long"]
    assert (held[0], held[-1], len(held)) == ("2020-01-07", "2020-01-25", 19)


FIFTHS = "def rule(df):\n    return df.index % 5 == 0"
# The script of a plan from before a rule could be counted as trades, as the journals hold it.
OLD_SCRIPT = """def rule(df):
    return df.index % 5 == 0

# From here on: one trade for each match, written by the follow journal of ALPHA Terminal.
import numpy as np
import pandas as pd
from alpha_terminal.setup_lab.controls import separate_matches as _separate_matches
from alpha_terminal.setup_lab.study import answers as _answers

trades, _free_from = [], 0
_true_bars = [int(_p) for _p in np.flatnonzero(_answers(df, rule)) if _p >= 0]
for _match in _separate_matches(_true_bars):
    if _match < _free_from or _match + 1 >= len(df):
        continue
    _free_from = _match + 3
    _left = min(_free_from, len(df) - 1)
    trades.append(
        {"entry_i": _match + 1, "exit_i": _left, "exit": float(df["close"].iloc[_left])}
    )
"""


@pytest.fixture
def forty(bars: Bars) -> Bars:
    """50 bars, of which the first 40 are shown."""
    opened = 100.0 + np.arange(50)
    prices = {"open": opened, "high": opened + 2, "low": opened - 2, "close": opened + 1}
    bars.frame = pd.DataFrame(
        {"ts": 1577836800 + np.arange(50) * 86400, **prices, "volume": 1000.0}
    )
    bars.shown = 40
    return bars


def test_a_rule_that_is_true_often_trades_each_match_with_no_trade_open(
    setup: Callable[..., None], forty: Bars, api: TerminalApi, state: Path
) -> None:
    setup(FIFTHS)
    said = follow(NAME, hold=3, api=api)
    assert "The days of the rule lie close together, so each match that comes when no" in said
    assert lines(state, "start")[0]["counted"] == "trades"
    forty.shown = 50
    update_follows(api)
    # Bar 40 is a match: in at the open of bar 41 and out at the close of bar 43; so is bar 45.
    none, long = "none", "long"
    wanted = [none, long, long, none, none, none, long, long, none, none]
    assert [row["position"] for row in lines(state, "day")] == wanted


def test_a_run_from_before_this_count_is_followed_as_it_was_counted(
    setup: Callable[..., None], forty: Bars, api: TerminalApi, state: Path
) -> None:
    setup(FIFTHS)
    row = read_rows()[0]
    row["readings"] = {
        key: value for key, value in row["readings"].items() if key not in ("counted", "match_runs")
    }
    ledger_path().unlink()
    append_row(row)
    said = follow(NAME, hold=3, api=api)
    assert "Its run joined 8 days into 1 match, and the follow counts in the same way." in said
    assert "run the rule again with setup_lab, save it and follow that run." in said
    (plan,) = lines(state, "start")
    assert (plan["script"], plan["counted"]) == (OLD_SCRIPT, "events")
    forty.shown = 50
    update_follows(api)
    assert [day["position"] for day in lines(state, "day")] == ["none"] * 10


def test_a_rule_that_cannot_run_starts_nothing(
    setup: Callable[..., None], bars: Bars, api: TerminalApi, state: Path
) -> None:
    setup()
    save_idea(NAME, run=1, code="def other(df):\n    return df.close > 0", api=api)
    assert follow(NAME, api=api).startswith("Nothing is followed. NameError: name 'rule'")
    assert not journal(state).exists()
    assert "whole number" in follow(NAME, hold=0, api=api)


# --- what can be followed ------------------------------------------------------------------------


def test_the_same_idea_again_says_since_when_and_never_changes(
    save: Save, bars: Bars, api: TerminalApi, state: Path
) -> None:
    first = save()
    follow(NAME, api=api)
    before = journal(state).read_bytes()
    bars.shown += 1
    again = follow(NAME, api=api)
    assert "2020-01-05" in again and f"run {first}" in again
    second = save(LEAVES)
    assert f"now holds run {second}" in follow(NAME, api=api)
    assert journal(state).read_bytes() == before


def test_a_monte_carlo_is_followed_by_its_base_run(
    save: Save, bars: Bars, api: TerminalApi, state: Path
) -> None:
    save(path="/montecarlo", permutations=0)
    follow(NAME, api=api)
    grow(bars, api, 1)
    assert lines(state, "day")[0]["position"] == "long"


def test_a_walk_forward_names_its_best_settings(
    save: Save, bars: Bars, api: TerminalApi, state: Path
) -> None:
    bars.shown = 10
    save(
        'n = int(params.get("fast", 2)); trades = [{"entry_i": n, "exit_i": 5}]',
        path="/walkforward",
    )
    best = read_rows()[-1]["readings"]["alphaBestParams"]
    assert follow(NAME, api=api) == (
        "This run tried many settings. Run a plain backtest with the ones you want "
        f"(best over all bars: {best}), save it, then follow it."
    )
    assert not journal(state).exists()


def test_what_cannot_be_repeated_on_new_daily_bars_says_why(
    save: Save, bars: Bars, api: TerminalApi, state: Path
) -> None:
    assert "no saved idea" in follow(NAME, api=api)
    save(frame="4h")
    assert "4h bars" in follow(NAME, api=api)
    save(alpha_data_source="My Data file 'BTC/USD', a local file")
    assert "My Data file" in follow(NAME, api=api)
    save("raise ValueError('no')")
    assert "ended with an error" in follow(NAME, api=api)
    row = append_row({"kind": "setup_trade", "market": "BTC/USD|1d", "labels": [], "costs": {}})
    save_idea(NAME, run=row["run_index"], api=api)
    assert "a stop and a target" in follow(NAME, api=api)
    assert not journal(state).exists()


# --- a failing idea ------------------------------------------------------------------------------


def test_a_failing_idea_is_one_line_and_stops_no_other(
    save: Save, bars: Bars, api: TerminalApi, state: Path
) -> None:
    save("assert len(df) < 7, 'too many bars'\ntrades = []", name="Breaks")
    save(name="Works")
    follow("Breaks", api=api)
    follow("Works", api=api)
    grow(bars, api, 1)
    update_follows(api)
    (error,) = lines(state, "error")
    assert "too many bars" in error["error"]
    assert len(lines(state, "day")) == 1
    assert "too many bars" in followed()


def test_a_market_that_sends_no_bars_is_an_error_line(
    save: Save, bars: Bars, api: TerminalApi, state: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save()
    follow(NAME, api=api)

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise ValueError("no such market")

    monkeypatch.setattr(bars, "candles", refuse)
    assert any("no such market" in sentence for sentence in update_follows(api))
    assert len(lines(state, "error")) == 1


# --- what is printed -----------------------------------------------------------------------------


def test_followed_prints_the_paper_result_beside_the_backtests_own_range(
    save: Save, bars: Bars, api: TerminalApi
) -> None:
    assert followed() == "No idea is followed yet."
    save()
    follow(NAME, api=api)
    assert "No completed day yet" in followed()
    grow(bars, api, 3)
    said = followed()
    # 104,801.960784 + 980.392157 over 102,841.176471, the equity at the start.
    assert "3 days followed: too few days to tell." in said
    assert "Paper return +2.86% after costs" in said
    assert "Sharpe" in said
    assert "Backtest's own range for 3 days" in said
    assert "Position now: long" in said
    words = {word.strip(".,:;()").lower() for word in said.split()}
    assert not words & set(FORBIDDEN_WORDS)


def test_a_free_run_says_not_after_costs(save: Save, bars: Bars, api: TerminalApi) -> None:
    save(commission_pct=0)
    assert "not after costs" in follow(NAME, api=api)
    grow(bars, api, 1)
    assert "not after costs" in followed()


def test_from_20_days_on_the_too_few_sentence_is_gone(
    save: Save, bars: Bars, api: TerminalApi, walk400: pd.DataFrame
) -> None:
    bars.frame, bars.shown = walk400, 300
    save()
    follow(NAME, api=api)
    bars.shown = 319
    update_follows(api)
    assert "19 days followed: too few days to tell." in followed()
    grow(bars, api, 1)
    assert "20 days followed." in followed()
    assert "too few" not in followed()


def test_the_range_is_that_of_paths_as_long_as_the_days_followed() -> None:
    assert usual_range([0.01] * 50, 3) == pytest.approx((1.01**3 - 1, 1.01**3 - 1))
    # One day of coin flips: each end of the range is one of the two sides.
    assert usual_range([0.02, -0.01] * 50, 1) == pytest.approx((-0.01, 0.02))
    assert usual_range([0.01], 3) is None
    low, high = usual_range(np.random.default_rng(1).normal(0, 0.01, 2000), 25)
    # The sum of 25 such days has a deviation of 5%, and 90% of a normal curve is 1.645 of them.
    assert math.isclose(high - low, 2 * 1.645 * 0.05, rel_tol=0.15)


def test_a_follow_is_ended_by_its_name_in_other_capitals(
    save: Save, bars: Bars, api: TerminalApi
) -> None:
    save()
    assert "is followed on paper" in follow(NAME.upper(), api=api)
    assert unfollow(NAME.upper()).startswith(f'"{NAME}" is no longer followed.')
    assert unfollow(NAME) == f'"{NAME}" is not followed.'


def test_unfollow_ends_the_follow_and_keeps_its_lines(
    save: Save, bars: Bars, api: TerminalApi, state: Path
) -> None:
    save()
    assert unfollow(NAME) == f'"{NAME}" is not followed.'
    follow(NAME, api=api)
    grow(bars, api, 1)
    before = journal(state).read_bytes()
    assert "no longer followed" in unfollow(NAME)
    bars.shown += 1
    assert update_follows(api) == []
    assert journal(state).read_bytes().startswith(before)
    assert len(lines(state, "day")) == 1
    assert "Ended on" in followed()
    assert "2020-01-07" in follow(NAME, api=api)  # a new follow starts at the newest day


def test_it_loads_no_broker_code() -> None:
    code = (
        "import sys, alpha_terminal.follow\n"
        "print([m for m in sys.modules if 'broker' in m.lower() or 'brueconnect' in m.lower()])"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


def test_the_added_bar_of_a_us_index_is_not_on_a_us_holiday(
    f10: Callable[..., pd.DataFrame], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(clean, "lookup", lambda symbol: "index")
    raw = f10().iloc[:5]
    raw["ts"] = [int(day.timestamp()) for day in pd.date_range("2026-08-31", "2026-09-04")]
    plan = {"asset_class": "index", "script": "trades = []", "options": {}, "bars_sha256": None}
    added = {
        symbol: f"{pd.Timestamp(int(seen.bars['ts'].iloc[-1]), unit='s'):%Y-%m-%d}"
        for symbol in ("NDX", "UK100")
        if (seen := replay({**plan, "symbol": symbol, "start": "2026-08-31"}, raw, {}))
    }
    # Monday is Labor Day: New York is closed and London is not.
    assert added == {"NDX": "2026-09-08", "UK100": "2026-09-07"}
