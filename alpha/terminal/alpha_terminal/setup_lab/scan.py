"""Which markets of the library's newest list show a setup now, each beside its own past.

It reads the stored bars and never the terminal, so a scan of the whole list takes seconds. The
past is that of `study.py` and the look-ahead check that of `ahead.py`, both only for the markets
the text can show. Without a match now the check runs on the few markets with the most earlier
matches: a rule that reads tomorrow is never true on the newest bar, so it would look like a quiet
day. A market that cannot be read is counted and never stops the others. A market
whose bars end before those of its class has no "now", so its match is named apart. The same holds
for each market of a class that the newest scan did not read, because beside its own class none of
them looks old. The whole call is one ledger row that counts each market as one try.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from time import monotonic

import numpy as np
import pandas as pd

from alpha_terminal.engine.costs import DEFAULT_COMMISSION_PCT
from alpha_terminal.engine.data_flags import largest_faults
from alpha_terminal.engine.marks import Part, rule_answers
from alpha_terminal.markets.universe import SMALL
from alpha_terminal.owner_code import RULE_ERRORS
from alpha_terminal.research.bars_store import BarsStoreError, listed, stored_bars
from alpha_terminal.setup_lab.ahead import check_lookahead, cut_counts
from alpha_terminal.setup_lab.controls import counted_as, kept_matches, match_list
from alpha_terminal.setup_lab.facts import lookahead_facts
from alpha_terminal.setup_lab.load import SetupLabError
from alpha_terminal.setup_lab.scan_report import MAX_MARKETS, render_scan
from alpha_terminal.setup_lab.study import (
    Rule,
    SetupLabResult,
    answers,
    forward_returns,
    horizon_figures,
    match_spans,
    record,
)
from alpha_terminal.text import day

HORIZON = 5
SEED = 7  # the default of `setup_lab`, so both draw the same random dates
VOLUME_BARS = 20
ERROR_CHARS = 200
CHECKED_WITHOUT = 5  # markets checked for look-ahead when none matches now
SAYS_NOTHING = (
    "A rule that reads later bars cannot be true on the newest bar, so this count says nothing "
    "about today."
)
NEVER_TRUE = "The rule was never true on any market, so it was not checked for look-ahead."
EMPTY = "The bars library is empty: run alpha-terminal scan to fill it, then ask again."


@dataclass(frozen=True)
class MarketRead:
    """One market of the library with the rule's answers on it."""

    symbol: str
    asset_class: str
    df: pd.DataFrame
    mask: np.ndarray
    true_bars: list[int]  # every bar where the rule is True, from the warm-up on
    counted: str  # how this market alone is counted
    matches: list[int]  # the separate matches among them, or as trades all of them

    @property
    def answers(self) -> tuple[dict[str, Part], np.ndarray]:
        """What the rule said here, for the marks of the ledger row."""
        return rule_answers(self.df["ts"].to_numpy(), {"": self.true_bars}, self.matches)


def _error_words(symbol: str, error: Exception) -> str:
    said = " ".join(str(error).split())[:ERROR_CHARS].rstrip(".")
    kind = "" if isinstance(error, SetupLabError) else f" ({type(error).__name__})"
    return f"{symbol}: {said}{kind}."


def class_days(held: list[dict]) -> dict[str, str]:
    """The last bar that most markets of each class have; on a tie, the later day.

    Only the rows of the newest refresh of a class count: after a scan that broke off, most of the
    class can still hold older bars. A row of before that field counts too.
    """
    newest: dict[str, str] = defaultdict(str)
    for row in held:
        name = row.get("asset_class") or ""
        newest[name] = max(newest[name], row.get("refreshed_at", ""))
    days: dict[str, Counter] = defaultdict(Counter)
    for row in held:
        name = row.get("asset_class") or ""
        if row.get("refreshed_at", newest[name]) == newest[name]:
            days[name][row["last"]] += 1
    return {
        name: max(counts, key=lambda last: (counts[last], last)) for name, counts in days.items()
    }


def unread_classes(held: list[dict], days: dict[str, str]) -> dict[str, dict]:
    """The classes that the newest scan did not read, each with its markets and its last day.

    Each scan asks for every market on the list, so a class that was read has a row of the newest
    refresh. A class whose rows are all of before that field counts as read. `days` is that of
    `class_days`.
    """
    asked: dict[str, list[str]] = defaultdict(list)
    for row in held:
        if "refreshed_at" in row:
            asked[row.get("asset_class") or ""].append(row["refreshed_at"])
    newest = max((max(dates) for dates in asked.values()), default="")
    sizes = Counter(row.get("asset_class") or "" for row in held)
    return {
        name: {"markets": sizes[name], "last": days[name]}
        for name in sorted(asked)
        if max(asked[name]) < newest
    }


def _match(read: MarketRead, within: int) -> list:
    """The latest match when it is recent enough, as a list of one or none."""
    df = read.df
    if not read.true_bars or len(df) - 1 - read.true_bars[-1] > within:
        return []
    latest = read.true_bars[-1]
    traded = (df["close"] * df["volume"]).tail(VOLUME_BARS).mean()
    return [
        {
            "symbol": read.symbol,
            "ts": int(df["ts"].iloc[latest]),
            "close": float(df["close"].iloc[latest]),
            "bars_since": len(df) - 1 - latest,
            "bars_to": int(df["ts"].iloc[-1]),
            "dollar_volume": 0.0 if pd.isna(traded) else float(traded),
            "counted": read.counted,
            # The last separate match is the present one, however long it has been true.
            "earlier": kept_matches(read.matches[:-1], read.counted, HORIZON),
        }
    ]


def _past(match: dict, df: pd.DataFrame, warmup: int) -> dict | str:
    """The figures after the earlier matches, or the sentence that says why there are none."""
    try:
        eligible = forward_returns(df, warmup, HORIZON, DEFAULT_COMMISSION_PCT)
    except SetupLabError as error:
        return str(error)
    ts = df["ts"].to_numpy(dtype=np.int64)
    seed_text = f"{match['symbol']}|{HORIZON}|{SEED}"
    return horizon_figures(ts, match["earlier"], eligible, HORIZON, seed_text, match["counted"])


def _lookahead_notes(checks: dict[str, dict]) -> list[str]:
    """What the check saw on the markets shown: every sentence of one market, or the first of many.

    A rule that reads later bars does it on every market, and 25 markets would fill the whole text.
    """
    notes = []
    for leave_out in ({"errors": 0}, {"flags": []}):
        said = {
            s: facts for s, check in checks.items() if (facts := lookahead_facts(check | leave_out))
        }
        if len(said) == 1:
            notes += [f"{symbol}: {fact}" for symbol, facts in said.items() for fact in facts]
        elif said:
            first = next(iter(said))
            notes += [
                f"{first}: {said[first][0]}",
                f"This was found on {len(said)} of the {len(checks)} markets checked; "
                f"{first} is the first.",
            ]
    return notes


def _most_matches(reads: list[MarketRead]) -> list[MarketRead]:
    """The few markets with the most matches; on a tie, the first by symbol."""
    ranked = sorted(reads, key=lambda read: (-len(read.matches), read.symbol))
    return [read for read in ranked if read.matches][:CHECKED_WITHOUT]


def _check_without_match(
    rule: Rule, often: list[MarketRead], markets: int
) -> tuple[dict[str, dict], list[str]]:
    """The look-ahead checks when no market matches now, and what to say of the count itself."""
    checks = {r.symbol: check_lookahead(r.df, rule, r.mask, r.matches) for r in often}
    if any(check["flags"] for check in checks.values()):
        return checks, [SAYS_NOTHING]
    return checks, [NEVER_TRUE] if markets and not often else []


def read_library(
    held: list[dict],
    rule_for: Callable[[str], Rule],
    warmup: int,
    use: Callable[[MarketRead], None],
    seconds: float = math.inf,
    load: Callable[[str], pd.DataFrame] = stored_bars,
) -> dict:
    """Run each market's rule and give the market to `use`; count what was skipped and why.

    `rule_for(symbol)` is the rule of one market: the same one for all in a setup, its own one when
    the matches come from the market's own events.
    `use` raises `SetupLabError` when the prices of a market cannot be used. The reading stops when
    `seconds` are used up, and `left` says how many markets were not reached. `load` gives the bars
    of one market by its symbol.
    """
    found: dict = {"markets": 0, "short": 0, "rule_errors": 0, "unreadable": 0, "bad_prices": 0}
    found |= {"left": 0, "bar_count": 0, "first_error": "", "bars_from": None, "bars_to": None}
    found["looks"] = []
    started = monotonic()
    for done, row in enumerate(held):
        if monotonic() - started >= seconds:
            found["left"] = len(held) - done
            break
        symbol = row["symbol"]
        try:
            df = load(symbol)
        except BarsStoreError:
            found["unreadable"] += 1
            continue
        if len(df) <= warmup:
            found["short"] += 1
            continue
        try:
            mask = answers(df, rule_for(symbol))
        except RULE_ERRORS as error:
            found["rule_errors"] += 1
            found["first_error"] = found["first_error"] or _error_words(symbol, error)
            continue
        true_bars = [int(p) for p in np.flatnonzero(mask) if p >= warmup]
        way = counted_as(true_bars)
        matches = match_list(true_bars, way)
        try:
            kind = row.get("asset_class") or ""
            use(MarketRead(symbol, kind, df, mask, true_bars, way, matches))
        except SetupLabError:
            found["bad_prices"] += 1
            continue
        first, last = int(df["ts"].iloc[0]), int(df["ts"].iloc[-1])
        found["markets"] += 1
        found["bar_count"] += len(df)
        found["bars_from"] = min(first, found["bars_from"] or first)
        found["bars_to"] = max(last, found["bars_to"] or last)
        found["looks"].append([symbol, last, matches])
    return found


def library_look_key(kind: str, settings: list, looks: list) -> str:
    """One identity per look at the library: without it the try count takes all looks as one."""
    return hashlib.sha256(json.dumps([kind, settings, looks]).encode()).hexdigest()


def scan_setup(
    rule: Rule,
    *,
    warmup: int = 0,
    within: int = 0,
    name: str = "setup",
    now: datetime | None = None,
) -> SetupLabResult:
    """The markets where `rule` is True on the newest completed bar, or up to `within` bars before.

    `rule(df)` and `warmup` are those of `setup_lab`; the bars are those the nightly scan stored.
    A match on a market whose bars end before those of its class is in `data["old"]`, and so is one
    in a class that the newest scan did not read; `data["unread"]` names those classes.
    `now` is the present time, which tells how old the library is.
    """
    if warmup < 0 or within < 0:
        raise SetupLabError("warmup and within must be 0 or more.")
    # A market that left the list may have ended, and then it has no today.
    held = listed()
    if not held:
        return SetupLabResult(text=EMPTY, data={"markets": 0, "matches": [], "old": []})
    newest = class_days(held)
    unread = unread_classes(held, newest)
    matches: list[dict] = []
    old: list[dict] = []
    behind: list[str] = []
    reads: dict[str, MarketRead] = {}
    often: list[MarketRead] = []

    def use(read: MarketRead) -> None:
        # Cut at each market, so that the bars of the whole library are never held at once.
        often[:] = _most_matches([*often, read])
        last, class_last = day(int(read.df["ts"].iloc[-1])), newest[read.asset_class]
        found = _match(read, within)
        class_read = read.asset_class not in unread
        if last < class_last or not class_read:
            behind.append(read.symbol)
            # The day of a class that was not read is old too, so it is nothing to compare with.
            beside = {"class_last": class_last if class_read else None}
            old.extend(match | beside for match in found)
        elif found:
            matches.extend(found)
            reads[read.symbol] = read

    data = read_library(held, lambda symbol: rule, warmup, use)
    key = library_look_key("setup_scan", [within, warmup], data.pop("looks"))
    last_day = max(row["last"] for row in held)
    today = (now or datetime.now(UTC)).astimezone(UTC).date()
    data |= {
        "matches": matches,
        "old": old,
        "behind": len(behind),
        "unread": unread,
        "symbol": "library",
        "name": name,
        "warmup": warmup,
        "within": within,
        "horizon": HORIZON,
        "seed": SEED,
        "commission_pct": DEFAULT_COMMISSION_PCT,
        "commission_from": "default",
        "last_day": last_day,
        "days_old": (today - date.fromisoformat(last_day)).days,
        "small": len(listed(group=SMALL)),
        "notes": [],
    }
    data["matches"].sort(key=lambda m: (-m["ts"], -m["dollar_volume"], m["symbol"]))
    checks, about_count = {}, []
    if not matches:
        checks, about_count = _check_without_match(rule, often, data["markets"])
    for match in data["matches"][:MAX_MARKETS]:
        read = reads[match["symbol"]]
        match["past"] = _past(match, read.df, warmup)
        ts = read.df["ts"].to_numpy(dtype=np.int64)
        spans = match_spans(ts, match["earlier"], [HORIZON])
        match["faults"] = largest_faults(read.df, spans)
        checks[read.symbol] = check_lookahead(read.df, rule, read.mask, read.matches)
    data["notes"] += _lookahead_notes(checks) + about_count
    options = {"name": name, "within": within, "horizons": [HORIZON]}
    seen = cut_counts(*checks.values())
    record("setup_scan", data, data["markets"], options, key, lookahead=seen)
    return SetupLabResult(text=render_scan(data), data=data)
