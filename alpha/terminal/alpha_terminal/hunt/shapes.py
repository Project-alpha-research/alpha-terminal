"""Shapes that the machine found: groups of price paths of 24 days, each cut to 5 turning points.

The groups come from the search part alone: `pip_windows` makes the turning points and
`make_groups` the groups, with a count that comes from the shapes and never from what they earned.
Each group is an idea a hold: it buys on the first day on which a market shows that shape. Nobody
knows a reason for any of them, and the idea says so.

The centres of all groups stand in the idea, because a window belongs to the nearest of them: the
second look must use the same ones. A later hunt on the same ground takes the centres that are
there, so that a corrected price does not make a whole new set of ideas out of the same shapes.
"""

from __future__ import annotations

import json
from collections.abc import Iterator

import numpy as np
import pandas as pd

from alpha_core import DataError
from alpha_patterns.pips import pip_windows
from alpha_terminal.hunt.reading import CUT, HOLDS, MIN_MARKETS, part
from alpha_terminal.hunt.signals import NONE, Scores
from alpha_terminal.hunt.store import Idea
from alpha_terminal.shapes.groups import begins, make_groups, nearest

MAKER = FAMILY = "shapes"
WINDOW, POINTS = 24, 5
TRAIN_ROWS, LEAST_ROWS = 6000, 50
WHY = "No reason is known: the machine found this shape in the prices."
_DIGITS = 5
_SMALL = 0.35  # of the window's own spread: a move below it is no turn worth a word


def turning_points(close: pd.Series, stride: int = 1) -> tuple[np.ndarray, pd.Index]:
    """The rescaled turning points of each window, and the day on which each window ends.

    A window without any move has no shape and is left out; the other windows of its market stay.
    """
    close = close[close > 0]
    if len(close) < WINDOW:
        return np.empty((0, POINTS)), close.index[:0]
    path = np.log(close.to_numpy(dtype=float))
    try:
        found = pip_windows(path, lookback=WINDOW, n_pips=POINTS, stride=stride)
        return found.matrix, close.index[found.end_index]
    except DataError:
        rows, ends = [], []
        for end in range(WINDOW - 1, len(path), stride):
            try:
                one = pip_windows(path[end - WINDOW + 1 : end + 1], lookback=WINDOW, n_pips=POINTS)
            except DataError:
                continue
            rows.append(one.matrix)
            ends.append(end)
        return np.concatenate([np.empty((0, POINTS)), *rows]), close.index[ends]


def find_centres(panel: object) -> np.ndarray | None:
    """The groups of windows that share no bar; None when there are too few to group."""
    rows = np.concatenate([turning_points(panel.close[name], WINDOW)[0] for name in panel.close])
    if len(rows) < LEAST_ROWS:
        return None
    try:
        centres = make_groups(rows[:: max(1, -(-len(rows) // TRAIN_ROWS))]).centers
    except ValueError:  # fewer different shapes than groups, as in prices that repeat themselves
        return None
    centres = centres.round(_DIGITS)
    # In an order of their own, so that the same shapes have the same numbers again.
    return centres[np.lexsort(centres.T[::-1])]


def words_of(centre: np.ndarray) -> str:
    """The path in words, such as "down, then up"."""
    moves: list[str] = []
    for step in np.diff(centre):
        word = "flat" if abs(step) < _SMALL else "up" if step > 0 else "down"
        if word != "flat" and word not in moves[-1:]:
            moves.append(word)
    return ", then ".join(moves) or "flat"


def _code(centres: list, group: int) -> str:
    return (
        "from alpha_terminal.hunt.shapes import matches\n\n"
        f"CENTRES = {json.dumps(centres)}\n\n\n"
        "def rule(df):\n"
        f'    return matches(df["close"], CENTRES, {group})\n'
    )


def _centres_of(ground: object, view: pd.DataFrame) -> np.ndarray | None:
    if len(view):
        there = view[(view["maker"] == MAKER) & (view["ground"] == ground.name)]
        if len(there):
            return np.array(_first_line(there["body"].iloc[0])[1])
    return find_centres(part(ground.load(), "search", ground.split_markets, CUT))


def _first_line(body: str) -> tuple[int, list]:
    group, centres = json.loads(body.partition("\n")[0])
    return group, centres


def shape_ideas(ground: object, view: pd.DataFrame) -> Iterator[Idea]:
    if len(ground.symbols()) < MIN_MARKETS:
        return
    centres = _centres_of(ground, view)
    if centres is None:
        return
    listed = centres.tolist()
    for group, centre in enumerate(centres):
        for hold in HOLDS:
            yield Idea(
                name=f"shape {group + 1} of {len(centres)}: {words_of(centre)}, {hold} days",
                kind="when",
                body=f"{json.dumps([group, listed])}\n{_code(listed, group)}",
                ground=ground.name,
                family=FAMILY,
                hold=hold,
                against=ground.against["when"],
                cost=ground.cost,
                why=WHY,
                other_side=NONE,
                maker=MAKER,
            )


def _labels(close: pd.DataFrame, centres: list) -> pd.DataFrame:
    """The group of the window that ends on each day; -1 where there is no window."""
    found = pd.DataFrame(-1, index=close.index, columns=close.columns)
    for name in close.columns:
        rows, days = turning_points(close[name])
        if len(rows):
            found.loc[days, name] = nearest(rows, np.array(centres))
    return found


def _first_days(labels: pd.Series, group: int) -> pd.Series:
    """The first day of each run, over the days of this market that have a window."""
    known = labels[labels >= 0]
    found = pd.Series(False, index=labels.index)
    found.loc[known.index[begins(known.to_numpy(), group)]] = True
    return found


def idea_table(idea: object, scores: Scores) -> pd.DataFrame:
    group, centres = _first_line(idea.body)
    # All shapes of a hunt have the same centres, so the windows are cut once for all of them.
    key = f"{MAKER} {json.dumps(centres)}"
    if key not in scores.kept:
        scores.kept[key] = _labels(scores.panel.close, centres)
    return scores.kept[key].apply(_first_days, group=group)


def matches(close: pd.Series, centres: list, group: int) -> np.ndarray:
    """True on the first day of each run of one shape, on one market, for the Setup Lab."""
    alone = close.reset_index(drop=True).to_frame("it")
    return _first_days(_labels(alone, centres)["it"], group).to_numpy()
