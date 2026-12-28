"""The same trades with another entry: wait for a first pullback, and count what is missed.

Why it is built this way: a better entry price is easy to show when the signals that never pulled
back are left out, and those are often the best ones. So every signal stays in the count. A signal
that was not filled gives 0, and its result at the first entry is shown apart.

The pullback rule, for a long: after the entry the test used, wait for the first completed bar
that closes below the close of the bar before it, and buy at the open of the next bar. The mirror
holds for a short. Only completed bars are read, so nothing later than the fill is used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Signal:
    entry_ts: int  # the second at which the test entered
    exit_ts: int  # the second at which it left
    entry: float
    exit: float
    side: int  # 1 long, -1 short


def pullback(ts: np.ndarray, opens: np.ndarray, closes: np.ndarray, signal: Signal, wait: int):
    """(second, price) of the pullback entry, or None when there is none before the exit.

    The first bar that can count is the second one after the signal's entry; `wait` is the number
    of bars that are watched. The fill must come before the exit.
    """
    first = int(np.searchsorted(ts, signal.entry_ts, side="left"))
    for i in range(first + 1, min(first + wait, len(ts) - 1)):
        if ts[i + 1] >= signal.exit_ts:
            return None
        if signal.side * (closes[i] - closes[i - 1]) < 0:
            return int(ts[i + 1]), float(opens[i + 1])
    return None


def result_pct(signal: Signal, price: float, side_pct: float) -> float:
    """The trade's result in percent of its entry price, after the commission on both sides."""
    gain = signal.side * (signal.exit - price) / price
    return 100.0 * gain - side_pct * (1.0 + signal.exit / price)


def compare(signals: list[Signal], bars, wait: int, side_pct: float) -> dict:
    """Both entries for every signal inside the intraday bars; percent figures after costs."""
    ts, opens, closes = (bars[c].to_numpy() for c in ("ts", "open", "close"))
    covered = [
        s for s in signals if len(ts) and ts[0] <= s.entry_ts and s.exit_ts <= ts[-1] + 86400
    ]
    first = np.array([result_pct(s, s.entry, side_pct) for s in covered])
    fills = [pullback(ts, opens, closes, s, wait) for s in covered]
    got = np.array([f is not None for f in fills], dtype=bool)
    later = np.array(
        [result_pct(s, f[1], side_pct) if f else 0.0 for s, f in zip(covered, fills, strict=True)]
    )
    waited = [(f[0] - s.entry_ts) / 3600 for s, f in zip(covered, fills, strict=True) if f]

    def mean(values: np.ndarray) -> float | None:
        return float(values.mean()) if len(values) else None

    return {
        "signals": len(signals),
        "covered": len(covered),
        "filled": int(got.sum()),
        "missed": int((~got).sum()),
        "first_all": mean(first),
        "pullback_all": mean(later),
        "first_of_filled": mean(first[got]),
        "pullback_of_filled": mean(later[got]),
        "first_of_missed": mean(first[~got]),
        "hours_waited": float(np.median(waited)) if waited else None,
        "differences": (later - first).tolist(),
    }
