"""Can the owner's eye pick the better of two charts? The pairs of that blind test, and its files.

Why it is built this way: the page may only show what the owner could have known at the match, so a
match is cut to its own bars before anything is drawn or read from them, and the pictures and the
outcomes are two files. The picks of four simple rules are written down before the first answer, so
that they cannot be chosen to look worse or better than the owner. The first answer to a pair
stays. No ledger row is written: this shows no outcome, and the score writes the row.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from alpha_terminal.engine.costs import DEFAULT_COMMISSION_PCT
from alpha_terminal.files import locked, write_whole
from alpha_terminal.paths import state_dir
from alpha_terminal.setup_lab.eye_check import (
    first_error,
    lookahead_counts,
    lookahead_line,
    misfit_lines,
)
from alpha_terminal.setup_lab.load import SetupLabError
from alpha_terminal.setup_lab.many import markets_of
from alpha_terminal.setup_lab.pictures import chart_svg
from alpha_terminal.setup_lab.scan import EMPTY, MarketRead, read_library
from alpha_terminal.setup_lab.scan_report import skipped_text
from alpha_terminal.setup_lab.study import Rule, complete_returns, forward_returns, generator
from alpha_terminal.terminal_api import default_url
from alpha_terminal.text import Reading, day

FOLDER = "eye-tests"
PATH = "/api/alpha/eye-test"
BARS = 60  # shown in a chart, the match among them, and needed before a match
_ID = re.compile(r"[0-9a-f]{8}")
_SETTINGS = ("name", "group", "horizon", "seed", "made", "pairs")


def _change(bars: pd.DataFrame, over: int) -> float:
    close = bars["close"].to_numpy(float)
    return close[-1] / close[-1 - over] - 1


def _volatility(bars: pd.DataFrame) -> float:
    return float(np.diff(np.log(bars["close"].to_numpy(float)[-21:])).std())


def _range(bars: pd.DataFrame) -> float:
    last = bars.iloc[-1]
    return (last["high"] - last["low"]) / last["close"]


# Fixed before any answer. Each picks the chart with the higher reading.
RULES: dict[str, Callable[[pd.DataFrame], float]] = {
    "fall_20": lambda bars: -_change(bars, 20),
    "rise_60": lambda bars: _change(bars, 60),
    "volatility_20": _volatility,
    "range_1": _range,
}


@dataclass(frozen=True)
class Match:
    symbol: str
    ts: int
    gain: float  # after costs
    bars: pd.DataFrame  # the 60 bars before the match and the match itself, and no later one


Pair = tuple[Match, Match]  # the left chart and the right one


def _matches(read: MarketRead, warmup: int, horizon: int) -> list[Match]:
    """The usable matches of one market, so far apart that no chart shows another one's outcome."""
    usable = forward_returns(read.df, warmup, horizon, DEFAULT_COMMISSION_PCT)
    complete, own = complete_returns(read.matches, usable)
    found: list[Match] = []
    free_from = BARS
    for bar, gain in zip(complete.tolist(), own.tolist(), strict=True):
        if bar >= free_from:
            bars = read.df.iloc[bar - BARS : bar + 1].copy()
            found.append(Match(read.symbol, int(read.df["ts"].iloc[bar]), gain, bars))
            free_from = bar + BARS + horizon
    return found


def _pairs(matches: list[Match], count: int, name: str, seed: int) -> list[Pair]:
    rng = generator(f"eye|{name}|{seed}")
    mixed = [matches[i] for i in rng.permutation(len(matches))]
    pairs: list[Pair] = []
    while mixed and len(pairs) < count:
        one = mixed.pop(0)
        for place, other in enumerate(mixed):
            if other.symbol != one.symbol and other.gain != one.gain:
                del mixed[place]
                pairs.append((one, other) if rng.random() < 0.5 else (other, one))
                break
    return pairs


def _picture(match: Match) -> str:
    prices = match.bars.iloc[1:][["open", "high", "low", "close"]]
    same_scale = prices / prices["close"].iloc[-1] * 100
    return chart_svg(same_scale, BARS - 1, "", [], before=BARS - 1, after=0)


def _pick(rule: Callable[[pd.DataFrame], float], pair: Pair) -> str:
    left, right = (rule(match.bars) for match in pair)
    return "R" if right > left else "L"


def _file(test_id: str, kind: str) -> Path:
    return state_dir() / FOLDER / f"{test_id}.{kind}.json"


def _damaged(path: Path) -> SetupLabError:
    return SetupLabError(
        f"The eye test file {path} cannot be read. Move it out of that folder, then ask again."
    )


def _read(path: Path) -> list | dict:
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError) as error:
        raise _damaged(path) from error


def read_key(test_id: str) -> dict | None:
    """The key of a test, with the answers so far; None when there is no such test."""
    # The id comes from an address, so it must not be able to name another file.
    if not _ID.fullmatch(test_id) or not _file(test_id, "key").exists():
        return None
    return _read(_file(test_id, "key"))


def open_pairs(test_id: str, key: dict) -> list[dict]:
    """The pictures of the pairs that have no answer yet; none when the test was ended."""
    if key.get("stopped"):
        return []
    asked = {pair["n"] for pair in key["pairs"] if pair["answer"] is None}
    return [pair for pair in _read(_file(test_id, "page")) if pair["n"] in asked]


def answered(key: dict) -> int:
    return sum(pair["answer"] is not None for pair in key["pairs"])


@contextmanager
def changing(test_id: str) -> Iterator[dict]:
    """The key of a test, held for the caller alone and stored when the caller changed it."""
    with locked(_file(test_id, "key"), SetupLabError):
        key = _read(_file(test_id, "key"))
        before = json.dumps(key)
        yield key
        if json.dumps(key) != before:
            _write(test_id, "key", key)


def store_answer(test_id: str, number: int, side: str) -> dict | None:
    """Keep the first answer to a pair, and give the key; None when there is no such test.

    A test that `eye_score` ended takes no more answers.
    """
    if read_key(test_id) is None:
        return None
    with changing(test_id) as key:
        pair = next((p for p in key["pairs"] if p["n"] == number), None)
        if pair is not None and pair["answer"] is None and not key.get("stopped"):
            pair["answer"] = side
    return key


def _write(test_id: str, kind: str, content: list | dict) -> None:
    write_whole(_file(test_id, kind), json.dumps(content).encode())


def _make(pairs: list[Pair], settings: dict, about: dict) -> tuple[str, dict]:
    """Write the two files. `settings` are the question; `about` is kept and is not in the id."""
    chosen = [[match.symbol, match.ts] for pair in pairs for match in pair]
    test_id = hashlib.sha256(json.dumps([*settings.values(), chosen]).encode()).hexdigest()[:8]
    page, rows = [], []
    for n, pair in enumerate(pairs, 1):
        sides = dict(zip(("left", "right"), pair, strict=True))
        page.append({"n": n, **{side: _picture(match) for side, match in sides.items()}})
        outcomes = {
            side: {"symbol": match.symbol, "ts": match.ts, "return": match.gain}
            for side, match in sides.items()
        }
        rules = {rule: _pick(reading, pair) for rule, reading in RULES.items()}
        rows.append({"n": n, **outcomes, "rules": rules, "answer": None})
    key = {
        **settings,
        **about,
        "commission_pct": DEFAULT_COMMISSION_PCT,
        "made": day(time.time()),
        "made_at": time.time(),  # two tests of one day: the score reads the newest
        "pairs": rows,
    }
    # The key comes last: a test exists when its key does, and then its pictures are there too.
    _write(test_id, "page", page)
    _write(test_id, "key", key)
    return test_id, key


def all_tests() -> list[tuple[str, dict]]:
    """The id and the key of each test, the newest last."""
    found = []
    for path in (state_dir() / FOLDER).glob("*.key.json"):
        key = _read(path)
        if not isinstance(key, dict) or any(setting not in key for setting in _SETTINGS):
            raise _damaged(path)
        found.append((path.name.removesuffix(".key.json"), key))
    # A test made before `made_at` was kept has only its day; `new=True` gave it a higher seed.
    return sorted(found, key=lambda t: (t[1]["made"], t[1].get("made_at", 0), t[1]["seed"]))


def tests_named(name: str) -> list[tuple[str, dict]]:
    """The tests with this name, the newest last; capitals do not count."""
    return [test for test in all_tests() if test[1]["name"].casefold() == name.casefold()]


def _earlier(name: str, group: str, horizon: int) -> dict[int, tuple[str, dict]]:
    """The tests already made of this question, by seed."""
    return {
        key["seed"]: (test_id, key)
        for test_id, key in tests_named(name)
        if (key["group"], key["horizon"]) == (group, horizon)
    }


def _again(test_id: str, key: dict, held: list[dict], rule: Rule, pairs: int) -> Reading:
    """An earlier test that comes back, with what was asked now and is not in it."""
    charts = [
        (pair[s]["symbol"], pair[s]["ts"]) for pair in key["pairs"] for s in ("left", "right")
    ]
    notes = misfit_lines(charts, held, rule)
    made_for = key.get("pairs_asked", pairs)
    if made_for != pairs:
        notes.append(
            f"{pairs} pairs were asked for; this test was made for {made_for}. "
            "new=True makes another one."
        )
    return _reading(test_id, key, notes)


def _reading(test_id: str, key: dict, notes: list[str]) -> Reading:
    count, done = len(key["pairs"]), answered(key)
    markets = len({pair[side]["symbol"] for pair in key["pairs"] for side in ("left", "right")})
    address = f"{default_url().rstrip('/')}{PATH}/{test_id}"
    lines = [
        f'Eye test "{key["name"]}" (seed {key["seed"]}): {count} pairs from {markets} markets, '
        f"each chart {BARS} bars up to the match.",
        *notes,
        *lookahead_line(key),
    ]
    if done == count:
        lines.append(
            f"All {count} pairs are answered: ask the assistant for your score. "
            "new=True makes another test."
        )
    elif key.get("stopped"):
        lines.append(
            f"This test was ended after {done} of {count} answers: ask the assistant for your "
            "score. new=True makes another test."
        )
    elif done:
        lines.append(f"{done} of {count} pairs {'is' if done == 1 else 'are'} answered; go on at:")
    else:
        lines.append("Open this page and pick with a click or with the left and right arrow keys:")
    lines += [address, "Daily bars are UTC days with extended hours; survivors only."]
    data = {
        "id": test_id,
        "address": address,
        "pairs": count,
        "markets": markets,
        "answered": done,
        "seed": key["seed"],
    }
    return Reading("\n".join(lines), data)


def eye_test(
    rule: Rule,
    *,
    name: str,
    group: str = "stock",
    pairs: int = 40,
    horizon: int = 5,
    warmup: int = 0,
    seed: int = 7,
    new: bool = False,
) -> Reading:
    """Pairs of charts of one setup without name, date or later bars; the owner picks the better.

    For the request "Test my eye on this setup, without names or dates." `rule(df)` and `warmup`
    are those of `setup_lab`, and `group` is a class of the bars library, as in `setup_many`. The
    answer holds the address of the page. The same name, group, horizon and seed give the same test
    back, with its answers, and say when its charts do not fit `rule`; `new=True` makes another one
    with the next free seed.
    """
    name = " ".join(name.split())
    if not name:
        raise SetupLabError("Give the setup a name: its eye test is found by it.")
    if pairs < 1 or horizon < 1 or warmup < 0:
        raise SetupLabError("pairs and horizon must be 1 or more, and warmup 0 or more.")
    group, held = markets_of(group)
    earlier = _earlier(name, group, horizon)
    if new:
        while seed in earlier:
            seed += 1
    elif seed in earlier:
        return _again(*earlier[seed], held, rule, pairs)
    if not held:
        return Reading(EMPTY, {"pairs": 0})
    matches: list[Match] = []
    found = read_library(
        held,
        lambda symbol: rule,
        warmup,
        lambda read: matches.extend(_matches(read, warmup, horizon)),
    )
    skipped = skipped_text(found)
    chosen = _pairs(matches, pairs, name, seed)
    if not chosen:
        said = (
            f"No pair can be made: a pair needs two markets, each with a match that has {BARS} "
            f"bars before it and {horizon} after it, and with different returns"
        )
        why = "" if skipped == "none" else f"; skipped markets: {skipped}"
        return Reading(" ".join([f"{said}{why}.", *first_error(found)]), {"pairs": 0})
    notes = []
    if len(chosen) < pairs:
        notes.append(f"{pairs} pairs were asked for; the usable matches give {len(chosen)}.")
    if skipped != "none":
        notes.append(f"Skipped markets: {skipped}.")
    if found["rule_errors"]:
        notes += first_error(found)
        notes.append("scan_setup names the first market where the rule raised an error.")
    settings = {"name": name, "group": group, "horizon": horizon, "seed": seed}
    charts = [(match.symbol, match.ts) for pair in chosen for match in pair]
    about = {"pairs_asked": pairs, "lookahead": lookahead_counts(charts, held, rule)}
    return _reading(*_make(chosen, settings, about), notes)
