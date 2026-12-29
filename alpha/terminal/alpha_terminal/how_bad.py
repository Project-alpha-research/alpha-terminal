"""How deep and how long a fall of a run could get, in three families of made-up paths.

One history shows one worst fall, and the next one can be deeper. `how_bad(12, fall_pct=30)` draws
a thousand paths as long as run 12 in each of three ways and reads the falls from them. A prompt
that leads here: "Could I sit through run 12? How likely is a fall of 30%?" Below them stand two
readings of what is real: what the run did in six known market falls (`engine/crises.py`), and what
one very bad day would do at the worst moment (`engine/shock.py`). A prompt for those: "What would
run 12 have done in March 2020, and in a one-day crash of 20%?"

Why it is built this way: no single way of drawing paths tells the whole truth. Blocks keep real
streaks but know no worse day than the run's worst; fat tails know worse days but lose the streaks;
the calm and wild draw keeps wild weeks together. So the three stand side by side, each with a
sentence about what it cannot show. The drawing itself is the carried, tested code. A bar is calm
or wild by the market's closes before it, never by its own.

It is a reading: no cut-off, and the fall it counts is the one the owner names. Nothing is chosen,
so the call writes one ledger row that adds no try.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from numbers import Integral, Real

import numpy as np
import pandas as pd

from alpha_core import DataError
from alpha_terminal.engine.benchmarks import PUTS_BACK
from alpha_terminal.engine.crises import HINDSIGHT, replay
from alpha_terminal.engine.montecarlo import CHUNK_CELLS, mean_block
from alpha_terminal.engine.recorded import (
    SURVIVORS,
    Recorded,
    RecordedError,
    load_run,
    record_look,
)
from alpha_terminal.engine.shock import shock_reading
from alpha_terminal.text import Reading, table
from alpha_validation.bootstrap import stationary_bootstrap_indices
from alpha_validation.path_montecarlo import (
    path_metric_arrays,
    regime_switching_return_paths,
    student_t_return_paths,
)

FALL, SHOCK, FEWEST, PATHS, MOST = 30.0, 20.0, 100, 1000, 20_000
PERCENTILES = (5, 50, 95)
DEVIATION_BARS = 20  # the bars behind one reading of how much the market moves
MIDDLE_BARS = 60  # the readings needed before their middle value is used
EACH_STATE = 20  # the bars the carried fit needs in the calm and in the wild state
BELL = 2.326  # one draw in a hundred from a bell curve lies this many deviations below its mean

# The name of each family and what its paths keep and lose. The key is part of its seed.
FAMILIES = {
    "blocks": (
        "Blocks",
        "Real stretches of this run in another order. It cannot show a day worse than the worst "
        "one in the run.",
    ),
    "fat-tails": (
        "Fat tails",
        "Every bar is drawn alone from a bell curve with fat tails. Days worse than any seen can "
        "come. Streaks, wild weeks and the days out of the market are lost.",
    ),
    "calm-or-wild": (
        "Calm or wild",
        "Bars are drawn from the calm or the wild days of this run, and the two take turns as "
        "often as they did.",
    ),
}


@dataclass(frozen=True)
class _Falls:
    """What is kept of a family: one figure for each path, and the bars of the first chunk read."""

    worst: np.ndarray
    below: np.ndarray
    share: float  # of the paths whose worst fall reached the named one
    tail: float  # the one-bar loss that 1 bar in 100 exceeds
    bell: float  # the same under a bell curve with the same mean and deviation


def calm_or_wild(close: pd.Series) -> pd.Series:
    """1 where the market was wild, 0 where it was calm, nan where that is not known yet.

    The label of a bar is made from the bars before it: the deviation of the last 20 returns
    against the middle of all such deviations so far, moved on by one bar.
    """
    moves = close.pct_change()
    spread = moves.rolling(DEVIATION_BARS).std()
    middle = spread.expanding(MIDDLE_BARS).median()
    return (spread > middle).astype(float).where(middle.notna()).shift(1)


def longest_below_high(paths: np.ndarray) -> np.ndarray:
    """For each path of returns, the longest unbroken run of bars below an earlier high.

    The start counts as a high. A run that the end of the path cuts off counts as it stands.
    """
    count, length = paths.shape
    equity = np.concatenate((np.ones((count, 1)), np.cumprod(1.0 + paths, axis=1)), axis=1)
    below = equity < np.maximum.accumulate(equity, axis=1)
    at = np.arange(length + 1, dtype=np.int32)
    last_high = np.maximum.accumulate(np.where(below, np.int32(0), at), axis=1)
    return (at - last_high).max(axis=1)


def draw(family: str, returns: np.ndarray, states: np.ndarray, count: int, seed: int) -> np.ndarray:
    """`count` paths of one family, each as long as `returns`; `states` may hold nan."""
    n = len(returns)
    if family == "blocks":
        rng = np.random.default_rng(seed)
        return returns[
            stationary_bootstrap_indices(n, mean_block=mean_block(n), n_resamples=count, rng=rng)
        ]
    if family == "fat-tails":
        return student_t_return_paths(returns, n_paths=count, seed=seed)
    known = ~np.isnan(states)
    return regime_switching_return_paths(
        returns[known], states[known].astype(np.int8), n_paths=count, length=n, seed=seed
    ).paths


def _why_not(family: str, returns: np.ndarray, states: np.ndarray) -> str:
    """Why this family has no paths, in plain words; empty when it can be drawn."""
    if len(returns) < 2:
        return "this run has fewer than 2 returns"
    if (returns <= -1).any():
        return "this run lost the whole account in one bar"
    if family == "fat-tails" and not np.ptp(returns) > 0:
        return "the returns of this run do not vary"
    calm, wild = int((states == 0).sum()), int((states == 1).sum())
    if family == "calm-or-wild" and min(calm, wild) < EACH_STATE:
        return (
            f"it needs at least {EACH_STATE} calm and {EACH_STATE} wild bars, not {calm} and {wild}"
        )
    return ""


def _seed(run: int, family: str, chunk: int) -> int:
    return int.from_bytes(sha256(f"how-bad:{run}:{family}:{chunk}".encode()).digest()[:8])


def _falls(make: Callable[[int, int], np.ndarray], length: int, paths: int, fall: float) -> _Falls:
    """Read the falls of `paths` paths, a chunk at a time; `make(count, chunk)` draws one chunk."""
    size = max(1, CHUNK_CELLS // (length + 1))
    worst, below, reached = [], [], 0
    for chunk, start in enumerate(range(0, paths, size)):
        drawn = make(min(size, paths - start), chunk)
        if chunk == 0:
            tail = -float(np.percentile(drawn, 1))
            bell = BELL * float(drawn.std(ddof=1)) - float(drawn.mean())
        found = path_metric_arrays(drawn, ruin_drawdown=fall)
        worst.append(found.maximum_drawdown)
        reached += int(found.ruined.sum())
        below.append(longest_below_high(drawn))
    return _Falls(np.concatenate(worst), np.concatenate(below), reached / paths, tail, bell)


def _three(values: np.ndarray) -> list[float]:
    return [float(v) for v in np.percentile(values, PERCENTILES)]


def _families(rec: Recorded, fall_pct: float, paths: int) -> tuple[dict[str, _Falls], list[str]]:
    """Each family that can be made, and the sentence of each family, made or not."""
    returns = np.array(rec.result["returns"], dtype="float64")
    # Joined on time, not on position: a script may drop rows of its frame.
    label = dict(zip(rec.bars["ts"].astype("int64"), calm_or_wild(rec.bars["close"]), strict=True))
    states = np.array([label.get(int(t), math.nan) for t in rec.result["ts"]], dtype="float64")
    made, said = {}, []
    for family, (name, says) in FAMILIES.items():
        reason = _why_not(family, returns, states)

        def make(count: int, chunk: int, family: str = family) -> np.ndarray:
            return draw(family, returns, states, count, _seed(rec.run, family, chunk))

        if not reason:
            try:
                made[family] = _falls(make, len(returns), paths, fall_pct / 100)
            except DataError as error:
                reason = str(error)
        said.append(f"{name}: not made, because {reason}." if reason else f"{name}: {says}")
    return made, said


def _own(rec: Recorded) -> tuple[float, int]:
    """The run's own worst fall and its longest time below a high, from its stored returns."""
    returns = np.array(rec.result["returns"], dtype="float64")
    equity = np.r_[1.0, np.cumprod(1.0 + returns)]
    deepest = float((1.0 - equity / np.maximum.accumulate(equity)).max())
    # A leveraged run can owe more than it had; the account is gone at 100%.
    return min(deepest, 1.0), int(longest_below_high(returns[None, :])[0])


def _table(own: tuple[float, int], made: dict[str, _Falls], per_year: float, fall: float) -> str:
    """The run's own figures, then one row for each family: 5th, 50th and 95th percentile."""
    scale, unit = (12 / per_year, "months") if per_year > 0 else (1.0, "bars")
    rows = [
        ["", "worst fall", f"longest below a high, {unit}", f"fell {fall:g}%"],
        ["This run", f"{own[0]:.1%}", f"{own[1] * scale:.1f}", ""],
    ]
    for family, found in made.items():
        falls = " / ".join(f"{v * 100:.1f}" for v in _three(found.worst))
        below = " / ".join(f"{v * scale:.1f}" for v in _three(found.below))
        rows.append([FAMILIES[family][0], f"{falls}%", below, f"{found.share:.1%} of paths"])
    return table(rows)


def _percent(name: str, given: object, default: float, said: list[str]) -> float:
    """A percent above 0 and at most 100; else the default, with a sentence added to `said`."""
    real = isinstance(given, Real) and not isinstance(given, bool)
    if real and 0 < given <= 100:
        return float(given)
    said.append(f"{name} must be above 0 and at most 100, so {default:g} is used.")
    return default


def _asked(fall_pct: object, paths: object, shock_pct: object) -> tuple[dict, list[str]]:
    """The settings as used, with a sentence for each that could not be read."""
    said: list[str] = []
    fall = _percent("fall_pct", fall_pct, FALL, said)
    shock = _percent("shock_pct", shock_pct, SHOCK, said)
    whole = isinstance(paths, Integral) and not isinstance(paths, bool)
    if not whole or not FEWEST <= paths <= MOST:
        paths = PATHS
        said.append(
            f"paths must be a whole number from {FEWEST} to {MOST:,}, so {PATHS:,} is used."
        )
    return {"fall_pct": fall, "paths": int(paths), "shock_pct": shock}, said


def _about_paths(made: dict[str, _Falls], count: int) -> list[str]:
    """What the figures of the drawn paths mean; nothing when no family could be made."""
    if not made:
        return []
    fat = made.get("fat-tails")
    tail = fat and (
        f"In the fat-tail paths 1 bar in 100 loses more than {fat.tail:.2%}; with a bell curve of "
        f"the same average and deviation {fat.bell:.2%}."
    )
    which = "All three" if len(made) == len(FAMILIES) else "These paths"
    lines = [
        f"Three figures: the 5th, 50th and 95th percentile of {count:,} paths as long as the run.",
        tail,
        f"{which} keep the average gain of this run. If that gain was luck, real falls can be "
        "deeper and last longer.",
    ]
    return [line for line in lines if line]


def _figures(own: tuple[float, int], made: dict[str, _Falls]) -> dict:
    fat = made.get("fat-tails")
    return {
        "own": {"worst_fall": own[0], "bars_below_high": own[1]},
        "families": {
            family: {
                "worst_fall": _three(found.worst),
                "bars_below_high": _three(found.below),
                "share_reached": found.share,
            }
            for family, found in made.items()
        },
        "one_bar_in_100": fat and {"fat_tails": fat.tail, "bell_curve": fat.bell},
    }


def how_bad(
    run: int, *, fall_pct: float = FALL, paths: int = PATHS, shock_pct: float = SHOCK
) -> Reading:
    """The worst falls and the longest waits for a new high that run `run` could have had.

    `fall_pct` is a fall you name; the share of paths that reached it is printed. `shock_pct` is
    the size of one very bad day, which is put at the worst moment of the run.
    """
    used, said = _asked(fall_pct, paths, shock_pct)
    try:
        rec = load_run(run)
    except RecordedError as problem:
        return Reading(str(problem), {})
    made, sentences = _families(rec, used["fall_pct"], used["paths"])
    own, seen = _own(rec), replay(rec)
    shocked, shock_figures = shock_reading(rec, used["shock_pct"])
    lines = [
        rec.headline(),
        _table(own, made, rec.per_year, used["fall_pct"]),
        *sentences,
        *_about_paths(made, used["paths"]),
        "Below a high means: until the account makes a new high, or the path ends.",
        "What this run did in known market falls:",
        *(found.line() for found in seen),
        HINDSIGHT,
        *([f"The market here is holding it. {PUTS_BACK}"] if "dividend" in rec.bars else []),
        *shocked,
        *said,
        SURVIVORS,
        record_look(rec.row, "how_bad", used),
    ]
    figures = {**_figures(own, made), "known_falls": seen, "shock": shock_figures}
    return Reading("\n".join(lines), figures)
