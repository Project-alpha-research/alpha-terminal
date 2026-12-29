"""Keep the day's headlines, each story once, and read back the ones on a symbol.

Why it is built this way: old headlines cannot be fetched again, so the daily scan stores the day's
feed in one file per UTC day, and the first copy of a day is never written over. The feed repeats
its posts for days, so a story that the files of the last 7 days hold is left out.

For a later tone score: read `hidden` only, and only lines with `hidden_names` above 0. A model that
knows the company knows what happened to it, so a score of the open headline would look ahead. With
`hidden_names` 0 the headline may still name a company that ALPHA does not know. A post whose symbol
has no row in the screener has only its symbol hidden.

Example prompt: "Which headlines did we keep on NVDA?"

    from alpha_terminal.kept import kept_headlines
    print(kept_headlines("NVDA"))
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from time import monotonic

from alpha_terminal.engine.datastore import _write_atomically
from alpha_terminal.kept.read import _count, _damage
from alpha_terminal.kept.store import read_lines
from alpha_terminal.kept.stories import Companies, Title
from alpha_terminal.paths import state_dir
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

REPEAT_DAYS = 7
# These two limits keep the printed text below 3,000 characters.
MAX_STORIES = 20
HEADLINE_CHARS = 100
_FOLDER = "kept/headlines"


def _file(day: date) -> Path:
    return state_dir() / _FOLDER / f"{day.isoformat()}.jsonl"


def keep_headlines(api: TerminalApi, rows: Sequence[Mapping], now: datetime) -> list[str]:
    """Store the day's stories, and return what the owner must know.

    `rows` are the screener rows that are kept; their names are the companies that can be hidden.
    `now` is when the feed is asked. A failure is a note, so the scan goes on.
    """
    if _file(now.astimezone(UTC).date()).exists():
        return []
    asked = monotonic()
    try:
        feed = api.get("/api/news/feed")
    except TerminalApiError as error:
        return [f"No headlines were kept in this scan: the news feed did not answer ({error})."]
    # The feed can take many seconds, and a headline must not carry a time before it was known.
    received = now.astimezone(UTC) + timedelta(seconds=round(monotonic() - asked))
    if not isinstance(feed, dict) or feed.get("live") is not True:
        return [
            "No headlines were kept in this scan: the news feed is not live, "
            "so its headlines are not from today."
        ]
    items = _items(feed)
    if not items:
        return ["No headlines were kept in this scan: the news feed was empty."]
    known, damaged = _recent(received.date())
    notes = [_damage(damaged, _FOLDER)] if damaged else []
    stories = _new_stories(items, known)
    if not stories:
        return notes
    if not rows:
        notes.append(
            "The company names were not known in this scan, so the headlines of the day are kept "
            "with only the symbols of posts hidden."
        )
    companies = Companies(rows)
    text = "".join(json.dumps(_line(story, companies, received)) + "\n" for story in stories)
    target = _file(received.date())
    try:
        _write_atomically(target.parent, target, text.encode())
    except OSError as error:
        notes.append(
            f"The headlines of {target.stem} could not be written ({error}). Check the disk, then "
            "run alpha-terminal scan again today: old headlines cannot be fetched again."
        )
    return notes


def kept_headlines(symbol: str, days: int = 30) -> str:
    """The stories kept on `symbol` in the last `days` UTC days, newest first, as text to print."""
    symbol = symbol.strip().upper()[:HEADLINE_CHARS]
    files = sorted(_file(date.min).parent.glob("*.jsonl"))
    if not files:
        return "No headline is kept yet; the daily scan (alpha-terminal scan) keeps the first."
    today = datetime.now(UTC).date()
    stories: list[dict] = []
    damaged: list[str] = []
    for path in files:
        if path.stem <= (today - timedelta(days=days)).isoformat():
            continue
        lines, whole = read_lines(path, "headline")
        if not whole:
            damaged.append(path.stem)
        stories += [{**line, "day": path.stem} for line in lines if symbol in line["symbols"]]
    # Both texts are in one form, so their order is the order of time.
    stories.sort(key=lambda s: (s["day"], s["first_seen"] or ""), reverse=True)
    window = f"in the last {_count(days, 'day')}"
    if stories:
        more = f"; the newest {MAX_STORIES} are shown" if len(stories) > MAX_STORIES else ""
        said = [f"{symbol}: {len(stories)} {_stories(len(stories))} kept {window}{more}."]
    else:
        said = [f"No headline is kept on {symbol} {window}."]
    shown = stories[:MAX_STORIES]
    said += [
        f"{s['day']}, {_count(len(s['sites']), 'site')}: "
        f"{' '.join(s['headline'].split())[:HEADLINE_CHARS]}"
        for s in shown
    ]
    if shown:
        said.append("The day is the day ALPHA kept the headline.")
    if any(not s["sites"] for s in shown):
        said.append("0 sites: the headline came as a post, and a post names no site.")
    if damaged:
        said.append(_damage(damaged, _FOLDER))
    said.append(f"Kept since {files[0].stem}.")
    return "\n".join(said)


def _stories(number: int) -> str:
    return "story" if number == 1 else "stories"


def _items(feed: Mapping) -> list[dict]:
    """The events and the posts in one form, in the order of time; without a time comes last."""
    items = []
    for kind, time_field in (("events", "seendate"), ("posts", "published_at")):
        listed = feed.get(kind)
        for raw in listed if isinstance(listed, list) else []:
            headline = raw.get("headline") if isinstance(raw, dict) else None
            if not isinstance(headline, str):
                continue
            title = Title.of(headline)
            if not title.text:
                continue
            symbols, site = raw.get("symbols"), raw.get("source")
            items.append(
                {
                    "headline": headline,
                    "title": title,
                    "seen": _time(raw.get(time_field)),
                    "site": site if isinstance(site, str) else "",
                    "symbols": [
                        s
                        for s in (symbols if isinstance(symbols, list) else [])
                        if isinstance(s, str) and s
                    ],
                }
            )
    last = datetime.max.replace(tzinfo=UTC)
    return sorted(items, key=lambda item: item["seen"] or last)


def _time(value: object) -> datetime | None:
    try:
        seen = datetime.fromisoformat(value) if isinstance(value, str) else None
    except ValueError:
        return None
    if seen is None:
        return None
    return seen.replace(tzinfo=UTC) if seen.tzinfo is None else seen.astimezone(UTC)


def _recent(today: date) -> tuple[list[Title], list[str]]:
    """The first titles of the last 7 days, and the days that cannot be read in full."""
    titles: list[Title] = []
    damaged: list[str] = []
    for back in range(1, REPEAT_DAYS + 1):
        path = _file(today - timedelta(days=back))
        if not path.exists():
            continue
        lines, whole = read_lines(path, "headline")
        titles += [Title.of(line["headline"]) for line in lines]
        if not whole:
            damaged.append(path.stem)
    return titles, damaged


def _new_stories(items: Sequence[dict], known: Sequence[Title]) -> list[list[dict]]:
    """The items of each story, the first one first, without the stories already kept."""
    firsts = list(known)
    stories: list[list[dict]] = [[] for _ in known]
    for item in items:
        at = next((i for i, t in enumerate(firsts) if t.same_story(item["title"])), None)
        if at is None:
            firsts.append(item["title"])
            stories.append([item])
        else:
            stories[at].append(item)
    return stories[len(known) :]


def _line(story: Sequence[dict], companies: Companies, received: datetime) -> dict:
    first = story[0]
    named = list(dict.fromkeys(symbol for item in story for symbol in item["symbols"]))
    hidden, count, symbols = companies.hide(first["headline"], named)
    return {
        "headline": first["headline"],
        "sites": list(dict.fromkeys(item["site"] for item in story if item["site"])),
        "count": len(story),
        "first_seen": first["seen"].isoformat() if first["seen"] else None,
        "received_at": received.isoformat(timespec="seconds"),
        "symbols": symbols,
        "hidden": hidden,
        "hidden_names": count,
    }
