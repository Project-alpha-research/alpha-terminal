"""What the stored runs say, as a flat list of facts a written number can be compared with.

Why it is built this way: a ledger row holds figures in three units (a percent, a share from 0 to 1,
a plain number) under names no answer uses. Here each becomes one `Fact` with its unit, its plain
label and the word an answer would use for it, so the checker compares like with like. The labels
are those of the report page. One thing is worked out: the difference between two figures, because
people write "0.21 higher" and the ledger keeps the two figures only.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

from alpha_terminal.engine.lookahead import figures_in
from alpha_terminal.engine.trials import OPTION_DEFAULTS
from alpha_terminal.reports.labels import PERCENT_OF_ONE, READING_LABELS
from alpha_terminal.text import day

# The word an answer uses, to the part of a reading's name that carries it. The first that fits.
TOPICS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("deflated", ("DeflatedSharpe",)),
    ("sharpe", ("Sharpe", "sharpeRatio")),
    ("fall", ("rawdownPct",)),
    ("factor", ("profitFactor",)),
    ("profit", ("netProfit",)),
    ("return", ("ReturnPerYearPct", "alphaRandomLowPct", "alphaRandomHighPct")),
    ("trades", ("totalTrades", "EarlierTrades", "RecentTrades", "SameBarTrades")),
    ("tries", ("TrialCount", "alphaEarlierLooks")),
    ("commission", ("alphaCostPct", "alphaCostTotal")),
    ("bars", ("Bars", "BarCount")),
)
TOPIC_WORDS = {
    "deflated": "the deflated Sharpe",
    "sharpe": "a Sharpe ratio",
    "fall": "a worst fall",
    "factor": "a profit factor",
    "profit": "a net profit",
    "return": "a return",
    "trades": "a number of trades",
    "tries": "a number of tries",
    "commission": "a commission",
    "bars": "a number of bars",
    "winners": "a number of winning trades",
    "losers": "a number of losing trades",
    "winrate": "a win rate",
    "avgtrade": "an average trade",
    "avgwin": "an average win",
    "avgloss": "an average loss",
    "maxwin": "a largest win",
    "maxloss": "a largest loss",
    "winstreak": "a number of wins in a row",
    "losestreak": "a number of losses in a row",
    "grossprofit": "a gross profit",
    "grossloss": "a gross loss",
}
# Whose figure a reading is when it is not the run's own, by the start of its name.
_SIDES = {
    "alphaHold": "holding",
    "alphaRandom": "random",
    "alphaEarlier": "earlier",
    "alphaRecent": "recent",
}
_SIDE_WORDS = {
    "holding": r"\b(?:hold|holding|held|the\s+market)\b",
    "random": r"\brandom\b",
    "earlier": r"\bearlier\b",
    "recent": r"\brecent\b",
}
_PART = re.compile(r"\b(?:earlier|recent)\b", re.IGNORECASE)
# Holding the market, and the reading of the strategy it stands beside.
_HOLDING = {
    "alphaHoldReturnPerYearPct": "alphaReturnPerYearPct",
    "alphaHoldSharpe": "sharpeRatio",
    "alphaHoldMaxDrawdownPct": "maxDrawdownPct",
}
_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])")


@dataclass(frozen=True)
class Fact:
    value: float
    unit: str  # "percent" (8.4 is 8.4%), "share" (0.41 is 41%) or "number"
    topic: str  # a key of TOPIC_WORDS, or "" when only the plain label is known
    label: str
    run: int  # 0 for a difference between two runs
    key: str = ""  # the name in the row; "" for a setting, which has no difference to compare
    side: str = ""  # a key of _SIDE_WORDS, or "" for a figure of the run itself
    pair: tuple[Fact, Fact] | None = None  # the two sides of a difference


def _topic(key: str) -> str:
    return next((name for name, parts in TOPICS if any(p in key for p in parts)), "")


def _side(key: str) -> str:
    return next((side for start, side in _SIDES.items() if key.startswith(start)), "")


def sides_named(before: str, after: str, own_words: str = "") -> set[str]:
    """The sides that the words before and after a number name. Of the earlier and the recent part
    only one can own it: the one in the number's own words right after it, else the nearest word
    before it, or without one the nearest after it."""
    around = f"{before} {after}"
    sides = {side for side, word in _SIDE_WORDS.items() if re.search(word, around, re.IGNORECASE)}
    if {"earlier", "recent"} <= sides:
        nearest = [
            *_PART.findall(own_words)[:1],
            *_PART.findall(before)[::-1],
            *_PART.findall(after),
        ]
        sides = sides - {"earlier", "recent"} | {nearest[0].lower()}
    return sides


def _unit(key: str) -> str:
    if key in PERCENT_OF_ONE:
        return "share"
    return "percent" if key.endswith("Pct") else "number"


def _flat(readings: Mapping, prefix: str = "") -> Iterator[tuple[str, float]]:
    """Every number in the readings, also those of a Setup Lab row's horizons."""
    for key, value in readings.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            yield from _flat(value, f"{name} ")
        elif isinstance(value, list):
            yield from _flat(dict(enumerate(value)), f"{name} ")
        elif isinstance(value, int | float) and not isinstance(value, bool):
            yield name, float(value)


def has_readings(row: Mapping) -> bool:
    return any(True for _ in _flat(figures_in(row.get("readings") or {})))


def run_facts(row: Mapping, script: str = "") -> list[Fact]:
    """The facts of one ledger row, and the numbers written in its script."""
    run = int(row["run_index"])
    found = []
    for key, value in _flat(row.get("readings") or {}):
        nested = " " in key
        # A Setup Lab horizon holds shares of 1 (its mean 0.012 is 1.2%) and plain counts.
        unit = ("number" if value == int(value) else "share") if nested else _unit(key)
        label = READING_LABELS.get(key, key)
        topic = "" if nested else _topic(key)
        found.append(Fact(value, unit, topic, label, run, key, _side(key)))
    costs = row.get("costs") or {}
    if costs.get("pct") is not None:
        pct = float(costs["pct"])
        found.append(Fact(pct, "percent", "commission", "Commission a side", run, "costs.pct"))
    for name in ("bar_count", "variants"):
        if row.get(name) is not None:
            topic = "bars" if name == "bar_count" else "tries"
            label = name.replace("_", " ")
            found.append(Fact(float(row[name]), "number", topic, label, run, name))
    options, net = row.get("options") or {}, (row.get("readings") or {}).get("netProfit")
    if net is not None:
        # An answer may name the money at the start and at the end. A row without the option ran on
        # the engine's own default.
        capital = float(options.get("capital") or OPTION_DEFAULTS["capital"])
        found.append(Fact(capital, "number", "profit", "Account at the start", run, "start"))
        found.append(Fact(capital + net, "number", "profit", "Account at the end", run, "end"))
    settings = [value for _, value in _flat(options)]
    settings += [float(text) for text in _NUMBER.findall(script)]
    # "after 5 bars" and "a 20-bar average" are settings, so a setting also answers to `bars`.
    found += [Fact(v, "number", "bars", "a setting of the rule", run) for v in settings]
    return found


def differences(facts: Sequence[Fact]) -> list[Fact]:
    """The differences an answer may state: the same reading in two runs, and in one run the earlier
    beside the recent part and the strategy beside holding. The value has no sign; `pair` keeps
    both sides, for the direction."""
    known = {(fact.run, fact.key): fact for fact in facts if fact.key}
    pairs = []
    by_key: dict[str, list[Fact]] = {}
    for (run, key), fact in known.items():
        by_key.setdefault(key, []).append(fact)
        for other_key in (key.replace("Earlier", "Recent"), _HOLDING.get(key, key)):
            other = known.get((run, other_key))
            if other_key != key and other is not None:
                pairs.append((fact, other, run))
    for same in by_key.values():
        pairs += [(first, second, 0) for first, second in combinations(same, 2)]
    return [
        Fact(
            abs(a.value - b.value),
            a.unit,
            a.topic,
            f"{a.label}, beside: {b.label}",
            run,
            pair=(a, b),
        )
        for a, b, run in pairs
    ]


def run_days(row: Mapping) -> set[str]:
    """The days an answer about this run may name: its first and last bar, its split, its record."""
    split = (row.get("readings") or {}).get("alphaSplitDate")
    known = {day(row.get("bars_from")), day(row.get("bars_to")), str(split or "")}
    return (known | {str(row.get("recorded_at") or "")[:10]}) - {""}
