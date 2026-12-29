"""The day's headlines and the pasted posts: what is kept, and what three calls read back.

Every headline, company and post here is made up. No test uses the network.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal import daily_scan as scan_module
from alpha_terminal.daily_scan import ScanReport, scan
from alpha_terminal.engine.ledger import ledger_path
from alpha_terminal.home.bars import Pacer
from alpha_terminal.kept import headlines as headlines_module
from alpha_terminal.kept import keep_post, kept_headlines, kept_posts
from alpha_terminal.kept import posts as posts_module
from alpha_terminal.kept.headlines import keep_headlines
from alpha_terminal.launcher import build_app
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from fastapi.testclient import TestClient

NOW = datetime(2026, 12, 9, 0, 30, tzinfo=UTC)
FED = "Fed holds rates steady as growth slows"
ROWS = [
    {"symbol": "NVDA", "name": "NVIDIA Corporation"},
    {"symbol": "EXWD", "name": "Example Widgets Inc"},
    {"symbol": "ZQA", "name": "Zed Quarry, Inc. Class A"},
    {"symbol": "ZQB", "name": "Zed Quarry, Inc."},
    {"symbol": "ABC", "name": "Abc Co"},
    {"symbol": "NONE", "name": None},
]


def event(headline: str, source: str = "a.example", seendate: str = "20261208T004500Z") -> dict:
    return {"headline": headline, "source": source, "seendate": seendate, "url": "", "summary": ""}


def post(headline: str, *symbols: str, at: str = "2026-12-08T10:00:00+00:00") -> dict:
    return {"headline": headline, "dek": "", "symbols": list(symbols), "published_at": at}


def feed(*events: dict, posts: tuple = (), live: bool = True) -> dict:
    return {"generated": "x", "live": live, "events": list(events), "posts": list(posts)}


class Feed:
    """Only the one question that `keep_headlines` asks."""

    def __init__(self, answer: object) -> None:
        self.answer = answer

    def get(self, path: str) -> object:
        assert path == "/api/news/feed"
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.fixture(autouse=True)
def state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "state"
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(path))
    return path


def file_of(state: Path, day: int = 9) -> Path:
    return state / "kept" / "headlines" / f"2026-12-{day:02}.jsonl"


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def keep(answer: object, day: int = 9) -> list[str]:
    return keep_headlines(Feed(answer), ROWS, NOW.replace(day=day))


def set_clock(monkeypatch: pytest.MonkeyPatch, module: object, now: datetime) -> None:
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(module, "datetime", Clock)


def test_one_story_from_many_sites_is_one_line(state: Path) -> None:
    same = (f"{FED} | Site B", FED, FED.upper(), FED.title())
    copies = [event(f"{FED} - Site A", "a.example", "20261208T001500Z")]
    copies += [event(title, "b.example") for title in same]

    # The first in time is last in the answer.
    assert keep(feed(*reversed(copies))) == []

    (story,) = lines(file_of(state))
    assert story == {
        "headline": f"{FED} - Site A",
        "sites": ["a.example", "b.example"],
        "count": 5,
        "first_seen": "2026-12-08T00:15:00+00:00",
        "received_at": "2026-12-09T00:30:00+00:00",
        "symbols": [],
        "hidden": f"{FED} - Site A",
        "hidden_names": 0,
    }


@pytest.mark.parametrize(
    ("first", "second", "stories"),
    [
        (FED, f"{FED} again", 1),
        (FED, "Fed raises rates sharply as growth slows", 2),
        (
            "Fed cuts rates by 25 points as growth slows",
            "Fed cuts rates by 50 points as growth slows",
            2,
        ),
        # 4 of 5 words is 80%, but the first has only 4 words.
        ("Growth slows this year", "Growth slows this year again", 2),
        # The last part has 5 words, so it is not the name of a site.
        ("Growth slows - and nobody quite knows why", "Growth slows", 2),
    ],
)
def test_when_two_titles_are_one_story(state: Path, first: str, second: str, stories: int) -> None:
    keep(feed(event(first), event(second)))
    assert len(lines(file_of(state))) == stories


def test_a_title_is_compared_with_the_first_one_of_a_story_only(state: Path) -> None:
    # Second and first share 9 of 10 words, third and second 9 of 11, third and first 8 of 11.
    first = "one two three four five six seven eight nine"
    second = "one two three four five six seven eight nine ten"
    third = "one two three four five six seven eight ten eleven"
    keep(feed(event(first), event(second), event(third)))
    assert [(s["headline"], s["count"]) for s in lines(file_of(state))] == [(first, 2), (third, 1)]


def test_a_story_of_the_last_7_days_is_left_out(state: Path) -> None:
    keep(feed(posts=(post(FED),)), day=2)
    assert keep(feed(posts=(post(FED),)), day=3) == []
    assert not file_of(state, 3).exists()
    keep(feed(event("Growth slows"), posts=(post(FED),)), day=9)
    assert [s["headline"] for s in lines(file_of(state, 9))] == ["Growth slows"]
    # Day 2 is 8 days before day 10.
    keep(feed(posts=(post(FED),)), day=10)
    assert [s["headline"] for s in lines(file_of(state, 10))] == [FED]


@pytest.mark.parametrize(
    ("item", "hidden", "count", "symbols"),
    [
        (
            post("NVIDIA beats estimates, NVDA jumps", "NVDA"),
            "the company beats estimates, the company jumps",
            2,
            ["NVDA"],
        ),
        (
            post("Nvidia Corporation's $nvda is not NVDAX", "NVDA"),
            "the company's the company is not NVDAX",
            2,
            ["NVDA"],
        ),
        (
            event("Shares of Example Widgets rise (EXWD)"),
            "Shares of the company rise (the company)",
            2,
            ["EXWD"],
        ),
        (event("Why $EXWD fell"), "Why the company fell", 1, ["EXWD"]),
        (
            event("example widgets are cheap this year"),
            "example widgets are cheap this year",
            0,
            [],
        ),
        # A bare symbol can be a word, and a short name of 3 letters is too short.
        (event("EXWD and Abc fell"), "EXWD and Abc fell", 0, []),
        # Two share classes of one company share the name.
        (event("Zed Quarry digs"), "the company digs", 1, ["ZQA", "ZQB"]),
        # A full name belongs to its own row only.
        (event("Zed Quarry, Inc. digs"), "the company digs", 1, ["ZQB"]),
    ],
)
def test_the_company_is_hidden(
    state: Path, item: dict, hidden: str, count: int, symbols: list[str]
) -> None:
    keep(feed(posts=(item,)) if "symbols" in item else feed(item))
    (story,) = lines(file_of(state))
    assert (story["hidden"], story["hidden_names"]) == (hidden, count)
    assert story["symbols"] == symbols


def test_a_feed_that_cannot_be_used_is_one_note(state: Path) -> None:
    answers = (
        feed(event(FED), live=False),
        feed(),
        ["not a feed"],
        TerminalApiError("The terminal does not answer."),
    )
    for answer in answers:
        (note,) = keep(answer)
        assert "eadline" in note
        assert not file_of(state).exists()


def test_odd_items_do_not_lose_the_others(state: Path) -> None:
    odd = [None, {"headline": 5}, event("???"), {**event("Growth slows"), "seendate": "soon"}]
    keep({**feed(*odd, event(FED)), "posts": None})
    # A story without a time comes after the ones with a time.
    assert [(s["headline"], s["first_seen"] is None) for s in lines(file_of(state))] == [
        (FED, False),
        ("Growth slows", True),
    ]


def test_a_damaged_line_is_named_and_the_others_are_used(state: Path) -> None:
    keep(feed(posts=(post(f"{FED} says NVDA", "NVDA"),)), day=8)
    with file_of(state, 8).open("a") as fh:
        fh.write("{half a line\n")

    (note,) = keep(feed(event("Growth slows"), posts=(post(f"{FED} says NVDA", "NVDA"),)))

    assert "2026-12-08" in note and "kept/headlines" in note
    assert [s["headline"] for s in lines(file_of(state))] == ["Growth slows"]


def test_the_time_of_a_headline_is_not_before_its_answer(state: Path, monkeypatch) -> None:
    ticks = iter([100.0, 112.0])
    monkeypatch.setattr(headlines_module, "monotonic", lambda: next(ticks))
    keep(feed(event(FED)))
    assert lines(file_of(state))[0]["received_at"] == "2026-12-09T00:30:12+00:00"


def test_reading_back_gives_the_newest_stories_of_one_symbol(state: Path, monkeypatch) -> None:
    set_clock(monkeypatch, headlines_module, NOW)
    assert "No headline is kept yet" in kept_headlines("NVDA")
    old, wide = NOW - timedelta(days=30), NOW - timedelta(days=29)
    keep_headlines(Feed(feed(posts=(post("Old news on NVDA", "NVDA"),))), ROWS, old)
    keep_headlines(Feed(feed(event("Example Widgets rise"))), ROWS, wide)
    first = post("NVDA opens a plant", "NVDA", at="2026-12-08T09:00:00Z")
    later = event("New chip of NVIDIA ships", seendate="20261208T100000Z")
    keep(feed(later, posts=(first,)))

    text = kept_headlines("nvda").splitlines()

    assert "2 stories" in text[0] and "NVDA" in text[0]
    assert text[1] == "2026-12-09, 1 site: New chip of NVIDIA ships"
    assert text[2].startswith("2026-12-09, 0 sites: NVDA opens a plant")
    assert text[-1] == "Kept since 2026-11-09."
    assert text.count("The day is the day ALPHA kept the headline.") == 1
    assert "Old news" in kept_headlines("NVDA", days=31)
    assert "No headline is kept on ZZZ" in kept_headlines("ZZZ")
    assert not ledger_path().exists()


def test_a_long_reading_stays_short(state: Path, monkeypatch) -> None:
    set_clock(monkeypatch, headlines_module, NOW)
    many = [post(f"NVDA {i} " + f"w{i} " * 100, "NVDA") for i in range(25)]
    keep(feed(posts=tuple(many)))

    text = kept_headlines("NVDA")

    assert "25 stories" in text and "newest 20" in text
    assert text.count("2026-12-09, ") == 20
    assert len(text) < 3000


def test_a_pasted_post_is_kept_once(state: Path, monkeypatch) -> None:
    set_clock(monkeypatch, posts_module, NOW)
    assert kept_posts() == "No post is kept yet."
    said = "Kept as an idea of 2026-12-09. It is a claim to test, not a signal."

    assert keep_post("Buy the dip.\nIt works.", source="a forum", link="https://x.example") == said
    set_clock(monkeypatch, posts_module, NOW + timedelta(days=1))
    # The day stays the day of the first paste.
    assert keep_post("  Buy the dip.\nIt works.\n").endswith(said)

    (kept,) = lines(state / "kept" / "posts.jsonl")
    assert kept == {
        "received_at": "2026-12-09T00:30:00+00:00",
        "text": "Buy the dip.\nIt works.",
        "source": "a forum",
        "link": "https://x.example",
    }
    assert "2026-12-09 (a forum): Buy the dip. It works." in kept_posts()
    assert "Nothing is kept" in keep_post("  ")
    assert not ledger_path().exists()


def test_long_and_many_posts_stay_short(state: Path) -> None:
    assert "4,000 characters" in keep_post("x" * 5000)
    assert len(lines(state / "kept" / "posts.jsonl")[0]["text"]) == 4000
    for i in range(25):
        keep_post(f"post {i} " + "y" * 200, source="s" * 200)

    text = kept_posts()

    assert "post 24 " + "y" * 89 + "..." in text.splitlines()[1]
    assert "post 24 " in text and "post 5 " in text and "post 4 " not in text
    assert text.index("post 24 ") < text.index("post 23 ")
    assert len(text) < 3000


def test_a_damaged_post_file_loses_nothing(state: Path) -> None:
    path = state / "kept" / "posts.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("{half a line")
    keep_post("Buy the dip.")
    assert path.read_text().startswith("{half a line\n")
    assert "Buy the dip." in kept_posts()
    assert "cannot be read" in kept_posts()

    path.unlink()
    path.mkdir()
    assert "Nothing is kept" in keep_post("Another.")
    assert "cannot be read" in kept_posts()


BARS = [
    [day.timestamp(), 10.0, 11.0, 9.0, 10.0, 1.0]
    for day in pd.bdate_range(end="2026-12-08", periods=300)
]
SCREENER = {
    "data": [
        {"symbol": "EXWD", "name": "Example Widgets Inc", "opt_volume": 5},
        {"symbol": "LEFT", "name": "Left Out Inc"},
    ]
}


class Recorder(TerminalApi):
    """The real app, with the bars, the screener and the news feed answered here."""

    def __init__(self, news: object) -> None:
        super().__init__(client=TestClient(build_app(), base_url="http://127.0.0.1"))
        self.answers = {
            "/api/candles": {"candles": BARS},
            "/api/screener": SCREENER,
            "/api/news/feed": news,
        }

    def get(self, path: str, params=None, **more):
        if path not in self.answers:
            return super().get(path, params, **more)
        if isinstance(self.answers[path], Exception):
            raise self.answers[path]
        return self.answers[path]


@pytest.fixture()
def run_scan(state: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., ScanReport]:
    set_clock(monkeypatch, scan_module, NOW)
    pacer = Pacer(clock=lambda: 0.0, sleep=lambda _s: None)
    return lambda api: scan(api, now=NOW, state=state, pacer=pacer, library=True)


def test_a_scan_keeps_the_headlines_of_the_day_once(run_scan, state: Path) -> None:
    api = Recorder(feed(event("Example Widgets rise"), event("Left Out falls")))

    report = run_scan(api)

    assert not [note for note in report.unwritten if "eadline" in note]
    # The screener's day does not keep the row of LEFT, so its name is not known here.
    assert [(s["headline"], s["symbols"]) for s in lines(file_of(state))] == [
        ("Example Widgets rise", ["EXWD"]),
        ("Left Out falls", []),
    ]
    before = file_of(state).read_bytes()
    api.answers["/api/news/feed"] = feed(event("Growth slows"))
    run_scan(api)
    assert file_of(state).read_bytes() == before


def test_a_failed_feed_is_one_note_and_the_scan_ends_well(run_scan, state: Path) -> None:
    report = run_scan(Recorder(TerminalApiError("no answer", 502)))

    (note,) = [note for note in report.unwritten if "eadline" in note]
    assert "no answer" in note
    assert not file_of(state).exists()
    assert len(report.library.written) >= report.markets


def test_without_the_screener_the_headlines_are_kept_and_the_gap_is_said(
    run_scan, state: Path
) -> None:
    api = Recorder(feed(event("Example Widgets rise")))
    api.answers["/api/screener"] = TerminalApiError("no key", 409)

    report = run_scan(api)

    (note,) = [note for note in report.unwritten if "eadline" in note]
    assert "names" in note
    assert lines(file_of(state))[0]["hidden_names"] == 0
