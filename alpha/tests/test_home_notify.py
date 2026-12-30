"""One Mac notification for what is new. No test starts osascript; a recorder stands for it."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pandas as pd
import pytest
from alpha_terminal import cli
from alpha_terminal import daily_scan as scan_module
from alpha_terminal.cli import main
from alpha_terminal.daily_scan import ScanReport, scan
from alpha_terminal.engine.ledger import ledger_path
from alpha_terminal.follow import unfollow
from alpha_terminal.follow.book import journal
from alpha_terminal.home import matches as matches_module
from alpha_terminal.home import notify as module
from alpha_terminal.home.matches import SetupToday, read_matches
from alpha_terminal.home.notify import MOST_CHARS, SCRIPT, tell
from alpha_terminal.home.seed import SeedResult
from alpha_terminal.journal import Journal, JournalError
from alpha_terminal.launcher import build_app
from alpha_terminal.markets.bars import Pacer, clean_daily_bars
from alpha_terminal.markets.universe import Market
from alpha_terminal.markets.us_calendar import sessions
from alpha_terminal.research.bars_store import refresh
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

FRIDAY = pd.Timestamp("2026-12-04")
DAY = pd.Timedelta(days=1)


@pytest.fixture(autouse=True)
def always_own_state(state: Path) -> None:
    """Each test here writes in the state folder."""


class Recorder:
    """In place of `subprocess.run`: keeps every command, and fails when told to."""

    def __init__(self) -> None:
        self.commands: list[list[str]] = []
        self.error: Exception | None = None
        self.code = 0

    def __call__(self, command: list[str], **options: object) -> subprocess.CompletedProcess:
        assert options["timeout"] == 10
        self.commands.append(command)
        if self.error:
            raise self.error
        return subprocess.CompletedProcess(command, self.code, b"", b"not allowed\n")

    def texts(self) -> list[str]:
        return [command[-1] for command in self.commands]


@pytest.fixture(autouse=True)
def sent(monkeypatch: pytest.MonkeyPatch) -> Recorder:
    recorder = Recorder()
    monkeypatch.setattr(module.subprocess, "run", recorder)
    return recorder


def setup(name: str = "Pullback", bar: str = "2026-12-04", **more: object) -> SetupToday:
    known = {"id": f"saved-{name}", "symbol": "SPY", "run": 1, "match": True, **more}
    return SetupToday(name=name, bar_day=bar, **known)


def begin(name: str, follow: str = "", **more: object) -> None:
    line = {"type": "start", "follow": follow or name, "idea": f"saved-{name}", "name": name}
    journal().add(lambda _rows: [line | more])


def add(follow: str, kind: str = "day", **values: object) -> None:
    line = {"type": kind, "follow": follow, **values}
    journal().add(lambda _rows: [line])


def paper_days(name: str, last: pd.Timestamp, *positions: str) -> None:
    """One line a day, the last one on `last`."""
    for back, position in zip(range(len(positions) - 1, -1, -1), positions, strict=True):
        add(name, day=f"{last - back * DAY:%Y-%m-%d}", position=position)


# --- what is told, and how often ----------------------------------------------------------------


def test_one_match_is_one_notification_until_there_is_a_new_bar(sent: Recorder) -> None:
    for _ in range(3):
        assert tell([setup()], FRIDAY) == []
    assert sent.texts() == ["Pullback matches on SPY."]
    tell([setup(bar="2026-12-07")], FRIDAY + 3 * DAY)
    assert len(sent.commands) == 2
    assert not ledger_path().exists()


def test_two_matches_and_a_change_of_position_are_one_call_that_names_all_three(
    sent: Recorder,
) -> None:
    begin("Gold trend")
    paper_days("Gold trend", FRIDAY, "long", "none")
    tell([setup(), setup("Dip", symbol="QQQ"), setup("Quiet", match=False)], FRIDAY)
    assert sent.texts() == [
        "Pullback matches on SPY. Dip matches on QQQ. Gold trend: long to none."
    ]


def test_an_old_bar_is_not_told_and_fridays_match_is_told_once_on_saturday(
    sent: Recorder,
) -> None:
    tell([setup("Old", stale=True)], FRIDAY)
    assert sent.commands == []
    for day in (FRIDAY + DAY, FRIDAY + 2 * DAY):
        tell([setup()], day)
    assert sent.texts() == ["Pullback matches on SPY."]


def test_a_setup_that_cannot_be_read_is_told_once_until_it_was_read(
    sent: Recorder, state: Path
) -> None:
    refused, read_again = setup(match=True, error="refused"), setup(match=False)
    once = "1 saved setup could not be read."
    for back in (3, 2, 1):
        assert tell([refused], FRIDAY - back * DAY) == []
    assert sent.texts() == [once]
    assert json.loads((state / "told.json").read_text()) == ["unread|saved-Pullback"]
    tell([], FRIDAY - DAY, 1)  # a scan that did not reach the setup did not read it
    tell([refused], FRIDAY - DAY)
    assert sent.texts() == [once]
    tell([read_again], FRIDAY)
    assert json.loads((state / "told.json").read_text()) == []
    for _ in range(2):
        tell([refused], FRIDAY + DAY)
    assert sent.texts() == [once, once]


def test_a_match_and_setups_that_cannot_be_read_are_one_notification(sent: Recorder) -> None:
    for _ in range(2):
        tell([setup(), setup("Dip", error="no")], FRIDAY)
    assert sent.texts() == ["Pullback matches on SPY. 1 saved setup could not be read."]
    # What was told before is not counted again beside news.
    tell([setup("New"), setup("Dip", error="no")], FRIDAY)
    assert sent.texts()[1:] == ["New matches on SPY."]


def test_a_refused_setup_is_told_once_also_after_many_other_keys(sent: Recorder) -> None:
    tell([setup("Dip", error="no")], FRIDAY - DAY)
    tell([setup(f"S{n}") for n in range(600)], FRIDAY)
    tell([setup("Dip", error="no")], FRIDAY)
    assert len(sent.commands) == 2


@pytest.fixture()
def scan_day(state: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Read one saved setup, true on the last bar of its market, on a day, and tell what was found.

    The market is the fund SPY unless the test names another one and its class.
    """
    idea = {"id": "saved-Up", "name": "Up", "run": 1, "kind": "setup_lab"}
    idea |= {"code": "def rule(df):\n    return df.close > 0", "why": "", "timeframe": "1d"}
    idea |= {"saved_at": "2026-11-01T00:00:00+00:00"}
    state.mkdir()

    def run(newest: str, day: str, asset_class: str = "etf", symbol: str = "SPY") -> None:
        (state / "saved-ideas.json").write_text(json.dumps([idea | {"symbol": symbol}]))
        monkeypatch.setattr(matches_module, "class_of", lambda *_a: (asset_class, ""))
        held = sessions("2026-01-01", newest)
        prices = dict.fromkeys(("open", "high", "low", "close", "volume"), 10.0)
        frame = pd.DataFrame({"ts": held.as_unit("s").asi8, **prices})
        monkeypatch.setattr(matches_module, "bars_of", lambda *_a: frame)
        at = pd.Timestamp(day)
        api = TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))
        found, _ = read_matches(api, at, (at + DAY).to_pydatetime().replace(tzinfo=UTC))
        assert [(one.match, one.error) for one in found] == [(True, "")]
        assert tell(found, at) == []

    return run


def test_a_match_of_two_weeks_ago_is_no_news_on_a_saturday(
    scan_day: Callable[[str, str], None], sent: Recorder, state: Path
) -> None:
    scan_day("2026-11-12", "2026-11-28")
    assert sent.commands == []
    assert not (state / "told.json").exists()


def test_the_match_before_a_holiday_is_told_once_on_the_holiday(
    scan_day: Callable[[str, str], None], sent: Recorder, state: Path
) -> None:
    for _ in range(2):
        scan_day("2026-11-25", "2026-11-26")
    assert sent.texts() == ["Up matches on SPY."]
    assert json.loads((state / "told.json").read_text()) == ["match|saved-Up|2026-11-25"]


def test_the_match_of_an_index_before_a_us_holiday_is_told_once_when_first_read_on_it(
    scan_day: Callable[..., None], sent: Recorder, state: Path
) -> None:
    for _ in range(2):
        scan_day("2026-09-04", "2026-09-07", "index", "NDX")
    assert sent.texts() == ["Up matches on NDX."]
    assert json.loads((state / "told.json").read_text()) == ["match|saved-Up|2026-09-04"]


def test_the_match_of_a_pair_before_new_year_is_told_once_when_first_read_on_the_holiday(
    scan_day: Callable[..., None], sent: Recorder, state: Path
) -> None:
    for _ in range(2):
        scan_day("2026-12-31", "2027-01-01", "forex")
    assert sent.texts() == ["Up matches on SPY."]
    assert json.loads((state / "told.json").read_text()) == ["match|saved-Up|2026-12-31"]


def test_a_match_on_a_bar_that_came_between_two_scans_is_told_once(
    sent: Recorder, state: Path
) -> None:
    only_then = "return df['ts'] == pd.Timestamp('2026-10-15').timestamp()"
    idea = {"id": "saved-Euro", "name": "Euro dip", "symbol": "EUR/USD", "run": 1}
    idea |= {"kind": "setup_lab", "code": f"def rule(df):\n    {only_then}", "why": ""}
    idea |= {"timeframe": "1d", "saved_at": "2026-10-01T00:00:00+00:00"}
    state.mkdir()
    (state / "saved-ideas.json").write_text(json.dumps([idea]))
    came = {"last": "2026-10-14"}

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/api/candles":
            return httpx.Response(200, json=[{"symbol": "EUR/USD", "category": "Forex"}])
        days = pd.bdate_range("2026-01-01", came["last"])
        return httpx.Response(200, json={"candles": [[d.timestamp(), *[10.0] * 5] for d in days]})

    client = httpx.Client(transport=httpx.MockTransport(answer), base_url="http://x")
    api = TerminalApi(client=client)

    def scan_at(hour: int) -> None:
        now = datetime(2026, 10, 16, hour, 30, tzinfo=UTC)
        refresh(api, [Market("EUR/USD", "forex")], Pacer(), today=now.date())
        found, _ = read_matches(api, pd.Timestamp("2026-10-15"), now)
        assert [one.error for one in found] == [""]
        assert tell(found, pd.Timestamp("2026-10-15")) == []

    scan_at(0)
    assert sent.commands == []
    came["last"] = "2026-10-15"
    for hour in (1, 2):
        scan_at(hour)
        assert sent.texts() == ["Euro dip matches on EUR/USD."]


def test_matches_of_the_oldest_of_many_setups_are_told_once(sent: Recorder, state: Path) -> None:
    ideas = [
        {"id": f"saved-{n}", "name": f"Idea {n}", "symbol": "SPY", "run": n, "kind": "setup_lab"}
        | {"code": f"def rule(df):\n    return df.close > {0 if n < 3 else 99}", "why": ""}
        | {"timeframe": "1d", "saved_at": f"2026-11-{n + 1:02}T00:00:00+00:00"}
        for n in range(22)
    ]
    state.mkdir()
    (state / "saved-ideas.json").write_text(json.dumps(ideas))

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/api/candles":
            return httpx.Response(200, json=[{"symbol": "SPY", "category": "ETFs"}])
        days = sessions("2026-01-01", f"{FRIDAY:%Y-%m-%d}")
        return httpx.Response(200, json={"candles": [[d.timestamp(), *[10.0] * 5] for d in days]})

    client = httpx.Client(transport=httpx.MockTransport(answer), base_url="http://x")
    for _ in range(2):
        found, left_out = read_matches(
            TerminalApi(client=client), FRIDAY, datetime(2026, 12, 5, 0, 30, tzinfo=UTC)
        )
        assert tell(found, FRIDAY, left_out) == []
    assert sent.texts() == ["Idea 2 matches on SPY. Idea 1 matches on SPY. Idea 0 matches on SPY."]


def test_a_followed_idea_is_told_when_it_enters_and_when_it_leaves(sent: Recorder) -> None:
    begin("Gold trend")
    for back, position in ((4, "none"), (3, "long"), (2, "long"), (1, "long"), (0, "none")):
        day = FRIDAY - back * DAY
        add("Gold trend", day=f"{day:%Y-%m-%d}", position=position)
        tell([], day)
        tell([], day)
    assert sent.texts() == ["Gold trend: none to long.", "Gold trend: long to none."]


def test_the_first_day_of_an_idea_is_no_change(sent: Recorder) -> None:
    begin("Gold trend")
    paper_days("Gold trend", FRIDAY, "long")
    assert tell([], FRIDAY) == []
    assert sent.commands == []


def test_days_that_come_at_once_are_all_compared(sent: Recorder) -> None:
    begin("Gold trend")
    paper_days("Gold trend", FRIDAY, "long", "none", "none")
    tell([], FRIDAY)
    assert sent.texts() == ["Gold trend: long to none."]


@pytest.mark.parametrize(
    ("day", "first", "then", "told"),
    [
        (23, ["21 long", "23 none"], ["22 none"], ["long to none"]),
        (30, ["28 none", "30 short"], ["29 short", "31 none"], ["none to short", "short to none"]),
        (30, ["28 none", "29 short", "30 short"], [], ["none to short"]),
    ],
)
def test_a_day_whose_bar_came_late_makes_no_news(
    sent: Recorder, day: int, first: list[str], then: list[str], told: list[str]
) -> None:
    begin("Coin")
    for at, lines in ((day, first), (day + 1, then)):
        for line in lines:
            number, position = line.split()
            add("Coin", day=f"2026-12-{number}", position=position)
        assert tell([], pd.Timestamp(f"2026-12-{at}")) == []
        assert sent.texts()[0] == f"Coin: {told[0]}."
    assert sent.texts() == [f"Coin: {change}." for change in told]


def test_lines_that_are_no_days_and_changes_of_long_ago_are_left_out(sent: Recorder) -> None:
    begin("Gold trend")
    # Seven days are looked at, the scan's day included: a change on the eighth is not told.
    paper_days("Gold trend", FRIDAY - 7 * DAY, "none", "long")
    was, now = {"position": "long", "return": 0.0}, {"position": "short", "return": 0.0}
    add("Gold trend", "changed", day="2026-11-27", was=was, now=now)
    add("Gold trend", "error", error="no bars")
    tell([], FRIDAY)
    assert sent.commands == []
    # The first day of the week is compared with the one before it.
    add("Gold trend", day="2026-11-28", position="none")
    tell([], FRIDAY)
    assert sent.texts() == ["Gold trend: long to none."]


def test_an_ended_follow_is_silent_and_a_new_one_starts_anew(sent: Recorder) -> None:
    begin("Gold trend")
    paper_days("Gold trend", FRIDAY - DAY, "long", "none")
    unfollow("Gold trend")
    tell([], FRIDAY)
    assert sent.commands == []
    begin("Gold trend", "again")
    add("again", day="2026-12-04", position="long")
    tell([], FRIDAY)
    assert sent.commands == []


def test_a_challenger_and_a_hidden_open_trade_are_not_told(sent: Recorder) -> None:
    begin("Gold trend")
    begin("run 18", beside="saved-Gold trend")
    begin("Gap fade", hides_open=True)
    for name in ("run 18", "Gap fade"):
        paper_days(name, FRIDAY, "long", "none")
    tell([], FRIDAY)
    assert sent.commands == []


# --- the words and the command ------------------------------------------------------------------


@pytest.mark.parametrize("name", ['x" & (do shell script "touch no") & "', "-e beep", "--"])
def test_a_name_is_an_argument_and_never_a_part_of_the_script(sent: Recorder, name: str) -> None:
    tell([setup(name)], FRIDAY)
    assert sent.commands == [["/usr/bin/osascript", "-e", SCRIPT, "--", f"{name} matches on SPY."]]
    assert SCRIPT.splitlines() == [
        "on run argv",
        'display notification (item 1 of argv) with title "ALPHA"',
        "end run",
    ]


def test_five_items_are_three_and_a_count(sent: Recorder) -> None:
    tell([setup(f"S{n}") for n in range(5)], FRIDAY)
    (text,) = sent.texts()
    assert text == ("S0 matches on SPY. S1 matches on SPY. S2 matches on SPY, and 2 more.")


def test_long_names_are_cut_so_that_the_whole_text_fits(sent: Recorder) -> None:
    tell([setup(f"{n} " + "a very long name " * 12, symbol="BTC/USD") for n in range(7)], FRIDAY)
    (text,) = sent.texts()
    assert len(text) <= MOST_CHARS == 180
    assert text.count("... matches on BTC/USD") == 3
    assert text.endswith(", and 4 more.")


def test_setups_that_were_not_looked_at_are_counted_and_the_text_still_fits(
    sent: Recorder,
) -> None:
    tell([setup()], FRIDAY, 1)
    tell([setup(f"{n} " + "a very long name " * 12) for n in range(7)], FRIDAY, 12)
    short, long = sent.texts()
    assert short == "Pullback matches on SPY. 1 saved setup was not looked at."
    assert long.endswith(", and 4 more. 12 saved setups were not looked at.")
    assert len(long) <= MOST_CHARS
    unread = [setup(f"U{n}", error="no") for n in range(12)]
    tell([*[setup(f"{n} " + "another long name " * 12) for n in range(7)], *unread], FRIDAY, 12)
    assert sent.texts()[2].endswith(
        ", and 4 more. 12 saved setups could not be read. 12 saved setups were not looked at."
    )
    assert len(sent.texts()[2]) <= MOST_CHARS


def test_the_words_never_tell_the_owner_what_to_do(sent: Recorder) -> None:
    begin("Gold")
    paper_days("Gold", FRIDAY, "none", "short")
    tell([setup()], FRIDAY)
    assert not {"buy", "sell"} & set(sent.texts()[0].lower().replace(".", "").split())


# --- the record ---------------------------------------------------------------------------------


@pytest.mark.parametrize("error", [FileNotFoundError("no osascript"), None])
def test_the_key_is_stored_before_the_sender_is_called(
    sent: Recorder, state: Path, error: Exception | None
) -> None:
    sent.error, sent.code = error, 1
    (note,) = tell([setup()], FRIDAY)
    assert note.startswith("Notification: not shown. ")
    assert json.loads((state / "told.json").read_text()) == ["match|saved-Pullback|2026-12-04"]
    assert tell([setup()], FRIDAY) == []
    assert len(sent.commands) == 1


def test_a_sender_that_raises_something_else_still_leaves_the_key(
    sent: Recorder, state: Path
) -> None:
    sent.error = KeyboardInterrupt()  # type: ignore[assignment]
    with pytest.raises(KeyboardInterrupt):
        tell([setup()], FRIDAY)
    assert (state / "told.json").exists()


@pytest.mark.parametrize("content", [b"{not json", b'{"keys": []}', b"[1, 2]", b"\xff\xfe"])
def test_a_damaged_record_is_set_aside_and_the_present_news_is_stored_but_not_sent(
    sent: Recorder, state: Path, content: bytes
) -> None:
    state.mkdir()
    (state / "told.json").write_bytes(content)
    (note,) = tell([setup()], FRIDAY)
    assert "could not be read" in note
    assert sent.commands == []
    (aside,) = state.glob("told-damaged-*.json")
    assert aside.read_bytes() == content
    assert str(aside) in note
    assert tell([setup()], FRIDAY) == []
    assert sent.commands == []
    tell([setup(bar="2026-12-07")], FRIDAY + 3 * DAY)
    assert len(sent.commands) == 1


def test_the_newest_five_hundred_keys_are_kept(state: Path) -> None:
    state.mkdir()
    (state / "told.json").write_text(json.dumps([f"k{n}" for n in range(500)]))
    tell([setup()], FRIDAY)
    keys = json.loads((state / "told.json").read_text())
    assert len(keys) == 500
    assert (keys[0], keys[-1]) == ("k1", "match|saved-Pullback|2026-12-04")


def test_six_hundred_matches_of_one_day_are_told_once(sent: Recorder) -> None:
    found = [setup(f"S{n}") for n in range(600)]
    for _ in range(2):
        assert tell(found, FRIDAY) == []
    assert len(sent.commands) == 1


def test_a_key_in_question_stays_while_its_setup_cannot_be_read(sent: Recorder) -> None:
    begin("Gold trend")
    paper_days("Gold trend", FRIDAY - 5 * DAY, "long", "none")
    tell([setup()], FRIDAY - DAY)
    # The market of `Pullback` does not answer in this scan, and many others are new.
    tell([setup(error="no"), *[setup(f"S{n}") for n in range(600)]], FRIDAY)
    assert len(sent.commands) == 2
    tell([setup()], FRIDAY)
    assert len(sent.commands) == 2


def test_an_old_key_falls_out_when_there_are_many(sent: Recorder, state: Path) -> None:
    tell([setup(bar="2026-11-27")], FRIDAY - 7 * DAY)
    tell([setup(f"S{n}") for n in range(600)], FRIDAY)
    keys = json.loads((state / "told.json").read_text())
    assert (len(keys), "match|saved-Pullback|2026-11-27" in keys) == (600, False)


def test_without_a_record_that_can_be_written_nothing_is_sent(sent: Recorder, state: Path) -> None:
    state.write_text("a file where the folder should be")
    notes = tell([setup()], FRIDAY)
    assert "Notification: not sent." in notes[-1]
    assert sent.commands == []


def test_a_follow_journal_that_cannot_be_read_leaves_the_matches(
    sent: Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
    def held(_journal: Journal) -> None:
        raise JournalError("It is held.")

    monkeypatch.setattr(Journal, "read", held)
    assert tell([setup()], FRIDAY) == ["Notification: without the followed ideas. It is held."]
    assert sent.texts() == ["Pullback matches on SPY."]


# --- the scan and the command -------------------------------------------------------------------


@pytest.fixture()
def run_scan(monkeypatch: pytest.MonkeyPatch) -> Callable[..., ScanReport]:
    """A scan over one made-up market in which the saved setup `Pullback` matches."""
    now = datetime(2026, 12, 5, 0, 30, tzinfo=UTC)
    raw = pd.DataFrame(
        {name: 10.0 for name in ("open", "high", "low", "close", "volume")},
        index=pd.bdate_range(end=FRIDAY, periods=320),
    )
    cleaned = {Market("SPY", "etf"): clean_daily_bars(raw, "etf", now)}
    monkeypatch.setattr(scan_module, "_read_bars", lambda *_a: (cleaned, []))
    monkeypatch.setattr(scan_module, "read_matches", lambda *_a: ([setup()], 0))
    api = TerminalApi(client=TestClient(build_app(), base_url="http://127.0.0.1"))
    return lambda **more: scan(api, now=now, **more)


def test_only_a_scan_that_is_asked_to_tells(
    run_scan: Callable[..., ScanReport], sent: Recorder, state: Path
) -> None:
    run_scan()
    assert sent.commands == []
    assert not (state / "told.json").exists()
    for _ in range(3):
        run_scan(notify=True)
    assert sent.texts() == ["Pullback matches on SPY."]
    sent.code = 1
    (state / "told.json").unlink()
    report = run_scan(notify=True)
    assert "Notification: not shown. not allowed" in report.unwritten
    assert report.brief_id


def test_the_command_passes_the_option_on(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[bool] = []

    def fake(_api: TerminalApi, **options: object) -> ScanReport:
        asked.append(options["notify"])
        return ScanReport(SeedResult("unchanged", "Same."), 0, {}, [], {})

    monkeypatch.setattr(cli, "scan", fake)
    assert main(["scan"]) == 0
    assert main(["scan", "--notify"]) == 0
    assert asked == [False, True]
