"""A state of the market read as a warning of a fall: how often it was right, and how late it came.

Why it is built this way: many people read a high VIX or a crowded trade as a sign that the market
will fall. That is worth something only beside the base rate, the share of all days that were
followed by a fall anyway; so every share here has that share beside it, with the false alarms and
the days from the high to the warning. The lowest close of the coming bars and the day of the high
are known only afterwards: this module describes the past and gives no signal.
"""

from __future__ import annotations

import numpy as np

# 90 against 100 is a fall of 10%, whatever the last digit of the division says.
_TOLERANCE = 1e-9


def _followed_by_a_fall(close: np.ndarray, fall: float, within: int) -> np.ndarray:
    """For each bar with `within` later bars: is one of their closes `fall` % under its own?"""
    if len(close) <= within:
        return np.zeros(0, dtype=bool)
    lowest = np.lib.stride_tricks.sliding_window_view(close[1:], within).min(axis=1)
    return 1 - lowest / close[: len(lowest)] >= fall / 100 - _TOLERANCE


def falls(close: np.ndarray, fall: float) -> list[tuple[int, int, int]]:
    """Each fall as three bars: the high, the first close `fall` % under it, the close back at it.

    The high is the last bar at the highest close so far. A fall that is not over at the last bar
    ends after it, at the number of bars.
    """
    found: list[tuple[int, int, int]] = []
    high, reached = 0, None
    for bar in range(len(close)):
        if close[bar] >= close[high]:
            if reached is not None:
                found.append((high, reached, bar))
            high, reached = bar, None
        elif reached is None and 1 - close[bar] / close[high] >= fall / 100 - _TOLERANCE:
            reached = bar
    return found if reached is None else [*found, (high, reached, len(close))]


def warning(close: np.ndarray, inside: np.ndarray, *, fall: float, within: int) -> dict:
    """The readings of the state `inside` (one yes or no for each bar) as a warning of a fall.

    `base` is the share of all counted bars that were followed by a fall. A warning starts on a bar
    in the state whose bar before was not in it. `delay` is the middle number of bars from the high
    to the first bar in the state, over the falls in which it came before the end.
    """
    followed = _followed_by_a_fall(close, fall, within)
    counted = inside[: len(followed)]
    starts = counted & ~np.r_[False, counted][: len(counted)]
    happened = falls(close, fall)
    waits = [np.flatnonzero(inside[high:end]) for high, _, end in happened]
    came = [int(wait[0]) for wait in waits if len(wait)]
    return {
        "counted": len(followed),
        "followed": int(followed.sum()),
        "base": float(followed.mean()) if len(followed) else None,
        "bars": int(counted.sum()),
        "bars_followed": int((counted & followed).sum()),
        "starts": int(starts.sum()),
        "false_starts": int((starts & ~followed).sum()),
        "falls": len(happened),
        "never": len(happened) - len(came),
        "delay": float(np.median(came)) if came else None,
    }


def warning_line(name: str, found: dict, within: int) -> str:
    """One sentence for the state `name`."""
    if not found["bars"]:
        return f"{name}: no bar with {within} later bars."
    delay, count = found["delay"], found["falls"]
    if not count:
        late = "there was no fall"
    elif delay is None:
        late = f"it never came in the {count} fall{'' if count == 1 else 's'}"
    else:
        bars = "1 bar" if delay == 1 else f"{delay:g} bars"
        falls_ = "1 fall" if count == 1 else f"middle of {count} falls"
        never = f", in {found['never']} it never came" if found["never"] else ""
        late = f"first there {bars} after the high ({falls_}{never})"
    return (
        f"{name}: after {found['bars_followed'] / found['bars']:.1%} of its {found['bars']:,} "
        f"bars; {found['false_starts']} of {found['starts']} warnings were not followed by a fall; "
        f"{late}."
    )
