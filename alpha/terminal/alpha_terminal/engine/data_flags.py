"""The price jumps and the holes of a test's own bars, in the words its result carries.

Why it is built this way: a jump that is really a data fault looks like profit, so the result that
used it says so, and says whether a trade was open then. Nothing is refused, removed or changed.
The rule itself is Home's (`home.bars.gaps_and_jumps`). A jump is named on every market: the reader
can judge a real crypto move, and no class lookup is needed. The engine and Setup Lab share these
words, so the same fault reads the same in both.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import pandas as pd

from alpha_terminal.home.bars import GAP_DAYS, JUMP_WORDS, Fault, gaps_and_jumps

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


def data_flags(candles: pd.DataFrame, trades: Iterable[Span]) -> tuple[dict[str, int], list[str]]:
    """The two counts and one sentence per kind found, for clean daily bars with a `ts` column."""
    gaps, jumps = _found(candles)
    sentences = []
    if jumps:
        top, one = _largest(jumps), len(jumps) == 1
        sentences.append(
            f"{len(jumps)} one-day {'move' if one else 'moves'} {JUMP_WORDS} "
            f"(largest {top.size:+.0%} on {top.day:%Y-%m-%d}): "
            f"check that {'it is a real price' if one else 'they are real prices'}."
            + _open_then(jumps, list(trades))
        )
    if gaps:
        top = _largest(gaps)
        sentences.append(
            f"{len(gaps)} {'gap' if len(gaps) == 1 else 'gaps'} over {GAP_DAYS} days "
            f"(longest {top.size} days, from {top.day:%Y-%m-%d})."
        )
    return {"alphaDataJumps": len(jumps), "alphaDataGaps": len(gaps)}, sentences
