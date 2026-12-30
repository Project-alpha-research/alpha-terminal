"""The price jumps and the holes of a test's own bars, in the words its result carries.

Why it is built this way: a jump that is really a data fault looks like profit, so the result that
used it says so, and says whether a trade was open then. Nothing is refused, removed or changed.
The rule itself is Home's (`home.bars.gaps_and_jumps`). A jump is named on every market: the reader
can judge a real crypto move, and no class lookup is needed. Every answer shares these words, also
those on many markets, so the same fault reads the same in all of them.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import pandas as pd

from alpha_terminal.home.bars import GAP_DAYS, JUMP_WORDS, Fault, gaps_and_jumps
from alpha_terminal.text import first_names

Span = tuple[int, int]  # the first and the last day of a trade, in epoch seconds


def _largest(faults: Sequence[Fault]) -> Fault:
    return max(faults, key=lambda fault: abs(fault.size))


def _open_jump(jumps: Sequence[Fault], spans: Sequence[Span]) -> Fault | None:
    """The largest jump a trade was open on."""
    crossed = [
        jump
        for jump in jumps
        if any(first <= jump.day.timestamp() <= last for first, last in spans)
    ]
    return _largest(crossed) if crossed else None


def _open_then(jumps: Sequence[Fault], spans: Sequence[Span]) -> str:
    """The sentence on the largest jump a trade was open on; empty when there is none."""
    crossed = _open_jump(jumps, spans)
    if crossed is None:
        return ""
    if crossed == _largest(jumps):
        return " A trade was open on that day."
    return f" A trade was open on the jump of {crossed.day:%Y-%m-%d}."


def _found(candles: pd.DataFrame) -> tuple[list[Fault], list[Fault]]:
    return gaps_and_jumps(candles.set_axis(pd.to_datetime(candles["ts"], unit="s")))


def largest_faults(candles: pd.DataFrame, trades: Iterable[Span]) -> dict[str, dict]:
    """The largest jump and the longest gap, for an answer on many markets with a line for all.

    A kind that was not found has no key. `open_on` is the day of the largest jump a trade was open
    on, or empty.
    """
    gaps, jumps = _found(candles)
    faults: dict[str, dict] = {}
    if jumps:
        top, crossed = _largest(jumps), _open_jump(jumps, list(trades))
        faults["jump"] = {
            "size": top.size,
            "day": f"{top.day:%Y-%m-%d}",
            "open_on": f"{crossed.day:%Y-%m-%d}" if crossed else "",
        }
    if gaps:
        top = _largest(gaps)
        faults["gap"] = {"size": top.size, "day": f"{top.day:%Y-%m-%d}"}
    return faults


def by_kind(markets: Mapping[str, Mapping[str, dict]]) -> dict[str, list[dict]]:
    """The markets with a jump and those with a gap, the largest first, from `largest_faults`."""
    return {
        kind: sorted(
            ({"symbol": name, **found[kind]} for name, found in markets.items() if kind in found),
            key=lambda fault: -abs(fault["size"]),
        )
        for kind in ("jump", "gap")
    }


def panel_faults(
    closes: pd.DataFrame, trades: Mapping[str, Sequence[Span]] | None = None
) -> dict[str, list[dict]]:
    """`by_kind` for a table of closes, days down and markets across.

    Each market is read on its own bars: a day on which only the others have one is no hole.
    `trades` holds the spans of each market that was traded.
    """
    markets = {}
    for name, column in closes.items():
        own = column[column > 0]
        candles = pd.DataFrame({"ts": own.index.as_unit("s").asi8, "close": own.to_numpy()})
        markets[name] = largest_faults(candles, (trades or {}).get(name, ()))
    return by_kind(markets)


def jump_words(jump: Mapping, held: str = "match") -> str:
    """One market's largest jump, as `largest_faults` gives it; `held` is what was open then."""
    said = f"{jump['size']:+.0%} on {jump['day']}"
    if not jump["open_on"]:
        return said
    where = "" if jump["open_on"] == jump["day"] else f" on the jump of {jump['open_on']}"
    return f"{said}, a {held} was open{where}"


def gap_words(gap: Mapping) -> str:
    return f"{gap['size']} days, from {gap['day']}"


def fault_lines(
    faults: Mapping[str, Sequence[Mapping]],
    markets: int,
    *,
    with_names: bool = True,
    held: str = "match",
) -> list[str]:
    """One line for each kind of fault in the bars of `markets` markets, with those that have it."""
    kinds = {
        "jump": (f"a one-day move {JUMP_WORDS}", lambda fault: jump_words(fault, held)),
        "gap": (f"a gap over {GAP_DAYS} days", gap_words),
    }
    lines = []
    for kind, (what, words) in kinds.items():
        if found := faults[kind]:
            verb = "has" if len(found) == 1 else "have"
            named = first_names([f"{fault['symbol']} ({words(fault)})" for fault in found])
            count = f"{len(found)} of {markets} market{'' if markets == 1 else 's'}"
            lines.append(f"{count} {verb} {what}" + (f": {named}." if with_names else "."))
    return lines


def counted_jumps(count: int) -> str:
    return f"{count} one-day {'move' if count == 1 else 'moves'} {JUMP_WORDS}"


def counted_gaps(count: int) -> str:
    return f"{count} {'gap' if count == 1 else 'gaps'} over {GAP_DAYS} days"


def short_faults(jumps: int | None, gaps: int | None) -> str:
    """The two counts for one line of a list, as "1 price jump, 2 gaps"; empty without a fault."""
    counts = {"price jump": jumps, "gap": gaps}
    return ", ".join(f"{n} {word}{'' if n == 1 else 's'}" for word, n in counts.items() if n)


def kept_faults(readings: Mapping) -> str:
    """The sentence on a kept run, from the two counts of its row; empty without a fault."""
    jumps, gaps = readings.get("alphaDataJumps"), readings.get("alphaDataGaps")
    found = [*([counted_jumps(jumps)] if jumps else []), *([counted_gaps(gaps)] if gaps else [])]
    if not found:
        return ""
    return f"The bars of this run have {' and '.join(found)}: check that the prices are real."


def data_flags(candles: pd.DataFrame, trades: Iterable[Span]) -> tuple[dict[str, int], list[str]]:
    """The two counts and one sentence per kind found, for clean daily bars with a `ts` column."""
    gaps, jumps = _found(candles)
    sentences = []
    if jumps:
        top, one = _largest(jumps), len(jumps) == 1
        sentences.append(
            f"{counted_jumps(len(jumps))} "
            f"(largest {top.size:+.0%} on {top.day:%Y-%m-%d}): "
            f"check that {'it is a real price' if one else 'they are real prices'}."
            + _open_then(jumps, list(trades))
        )
    if gaps:
        top = _largest(gaps)
        sentences.append(
            f"{counted_gaps(len(gaps))} (longest {top.size} days, from {top.day:%Y-%m-%d})."
        )
    return {"alphaDataJumps": len(jumps), "alphaDataGaps": len(gaps)}, sentences
