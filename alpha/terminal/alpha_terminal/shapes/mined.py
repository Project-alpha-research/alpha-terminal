"""What followed each group of shapes, on years the groups were not made from.

Why it is built this way: a search over many shapes always finds one that did well. So the groups
are made from the shapes of the training years alone, and what followed is read apart for those
years and for the unseen years. A match's difference is its return less the average of all the dates
of the same market in the same part (that average is what random dates give in the long run), so a
market that rose is no merit of the shape. Matches on the same days count as one event in the range
(`setup_lab.blocks`).

No look-ahead: a window ends at the match bar, a training window's outcome is known before the
unseen part begins, and the centres never move after training. Whether a market takes part in the
training is decided from its bars before the unseen part alone: what comes later (a flat stretch,
more bars of a young market) can change only the unseen reading.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from alpha_core import DataError
from alpha_patterns.pips import pip_windows
from alpha_terminal.ideas.setup_notes import FEW_MATCHES
from alpha_terminal.setup_lab.blocks import block_days, mean_range
from alpha_terminal.setup_lab.controls import eligible_returns, separate_matches
from alpha_terminal.shapes.groups import Groups, begins, make_groups, nearest

TRAIN_ROWS = 6000
PARTS = ("training", "unseen")


@dataclass
class _Read:
    ts: np.ndarray  # the time of each window's last bar
    rows: np.ndarray  # its rescaled turning points
    ends: np.ndarray
    returns: np.ndarray  # after the next open, by bar; nan when the horizon is not complete


@dataclass
class Mined:
    groups: Groups
    split: int  # the first second of the unseen part
    rows: list[dict] = field(default_factory=list)  # one a group, in the order of the centres
    markets: int = 0
    left_out: dict[str, str] = field(default_factory=dict)
    windows: int = 0
    one_part: dict[str, str] = field(default_factory=dict)  # read in one part only, and why


def _read(bars: pd.DataFrame, window: int, points: int, horizon: int, cost: float) -> _Read:
    close = np.log(bars["close"].to_numpy(dtype=float))
    found = pip_windows(close, lookback=window, n_pips=points)
    returns = np.full(len(bars), np.nan)
    at, after = eligible_returns(bars["open"], bars["close"], window - 1, horizon, cost)
    returns[at] = after
    return _Read(bars["ts"].to_numpy(dtype=np.int64), found.matrix, found.end_index, returns)


def _read_library(
    library: Mapping[str, pd.DataFrame], split: int, needed: int, read_bars: Callable
) -> tuple[dict[str, _Read], dict[str, str], dict[str, str]]:
    """The markets that can be read, those left out, and those read in one part only."""
    read: dict[str, _Read] = {}
    left_out: dict[str, str] = {}
    one_part: dict[str, str] = {}
    for symbol, bars in library.items():
        if len(bars) < needed:
            left_out[symbol] = "too few bars"
            continue
        early = bars[bars["ts"] < split]
        trains = len(early) >= needed
        try:
            read[symbol] = read_bars(bars)
            if not trains:
                one_part[symbol] = "not in the training part: too few bars before the unseen part"
        except (DataError, ValueError) as error:
            left_out[symbol] = str(error)
            if not trains:
                continue
            # A fault after the split must not take the market out of the training.
            try:
                read[symbol] = read_bars(early)
            except (DataError, ValueError):
                continue
            one_part[symbol] = f"not in the unseen part: {left_out.pop(symbol)}"
    return read, left_out, one_part


def _training_rows(read: Mapping[str, _Read], known_by: Mapping, window: int) -> np.ndarray:
    """Windows of the training part that share no bar, thinned evenly to `TRAIN_ROWS`."""
    parts = []
    for symbol, one in read.items():
        inside = np.flatnonzero(one.ends < known_by[symbol])
        parts.append(one.rows[inside[::window]])
    rows = np.concatenate(parts)
    step = max(1, -(-len(rows) // TRAIN_ROWS))
    return rows[::step]


def mine(
    library: Mapping[str, pd.DataFrame],
    *,
    window: int = 24,
    points: int = 5,
    horizon: int = 10,
    cost: float = 0.002,
    split: int,
    seed: int = 7,
) -> Mined:
    """Group the shapes of `library` (symbol to `ts, open, high, low, close`) and read each group.

    `cost` is the commission of both sides as a fraction. `split` is the first second of the unseen
    part. A training match counts only when its outcome is known before `split`.
    """
    needed = 2 * window + horizon
    read, left_out, one_part = _read_library(
        library, split, needed, lambda bars: _read(bars, window, points, horizon, cost)
    )
    unseen_at = {s: int(np.searchsorted(one.ts, split)) for s, one in read.items()}
    # The last training bar is `horizon` bars before the first unseen one, so no outcome crosses.
    known_by = {s: at - horizon if at >= needed else 0 for s, at in unseen_at.items()}
    groups = make_groups(_training_rows(read, known_by, window), seed=seed)
    answer = Mined(groups, split, markets=len(read), left_out=left_out, one_part=one_part)
    kept: list[dict] = [{p: ([], []) for p in PARTS} for _ in groups.centers]
    for symbol, one in read.items():
        answer.windows += len(one.rows)
        labels = nearest(one.rows, groups.centers)
        spans = {"training": (0, known_by[symbol]), "unseen": (unseen_at[symbol], len(one.ts))}
        for part, (low, high) in spans.items():
            usual = one.returns[max(low, window - 1) : max(high, 0)]
            if not np.isfinite(usual).any():
                continue
            usual_mean = float(np.nanmean(usual))
            for g in range(len(groups.centers)):
                ends = one.ends[begins(labels, g)]
                ends = np.array(separate_matches(ends.tolist()), dtype=np.int64)
                ends = ends[(ends >= low) & (ends < high)]
                ends = ends[np.isfinite(one.returns[ends])]
                kept[g][part][0].extend(one.ts[ends].tolist())
                kept[g][part][1].extend((one.returns[ends] - usual_mean).tolist())
    answer.rows = [_figures(g, found, horizon, seed) for g, found in enumerate(kept)]
    return answer


def _figures(group: int, found: dict, horizon: int, seed: int) -> dict:
    row: dict = {"group": group}
    for part, (ts, differences) in found.items():
        values = np.array(differences)
        if len(values):
            seed_text = f"mine|{group}|{part}|{horizon}|{seed}"
            span, blocks = mean_range(np.array(ts), values, block_days(horizon), seed_text)
        else:
            span, blocks = None, 0
        row[part] = {
            "matches": len(values),
            "difference": float(values.mean()) if len(values) else None,
            # From a few blocks the drawn range is far too narrow: chance alone would stand out.
            "range": span if blocks >= FEW_MATCHES else None,
            "blocks": blocks,
        }
    return row
