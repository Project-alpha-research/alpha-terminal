"""The statistics of the edge hunt: what is left of an idea, and how much of it can be luck.

Each part is a proven one: least squares with Newey-West ranges from `statsmodels`, with the lags
and the small-sample step of the carried `alpha_validation.factor_attribution`; the correction for
many tries of Benjamini and Hochberg and the grouping of look-alikes from `scipy`. Only `chance`,
the simulated hunt, is ours. All of these are readings: nothing here drops an idea.

`statsmodels` is loaded inside `line`, because it takes a second and the terminal must start fast.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import false_discovery_control, norm
from scipy.stats import t as student

from alpha_terminal.hunt.reading import rank_money, read

COMPARED = 5000  # the most ideas of one hunt that are held beside each other
ALIKE_FROM = 0.5  # a link above this makes two ideas look-alikes
COUNT_AT = 0.10  # `chance` counts a corrected number up to this as named; its text says so
OPPOSITE = "the opposite of "  # before the name of a column that the series moves against
_DUST = 1e-8
_HALVES_LINK = 0.7  # of the same idea in the two halves of the markets, from the design's own runs
_BLOCK = 2_000_000


class Line(NamedTuple):
    """What a series earns a day that the known columns do not explain."""

    left: float
    t: float
    p: float  # one side: a losing series has a p near 1
    explained: float  # share of the moves that the columns explain
    by: str  # the column that explains most, after `OPPOSITE` when its link is below 0


def line(series: Sequence[float], known: pd.DataFrame | None = None) -> Line:
    """The constant of `series` beside the columns of `known`, with its Newey-West t.

    The lags do not grow with the days held. The series has one row a day and no overlap in it, and
    with long lags the range comes out too small, so noise would look like a find.
    """
    import statsmodels.api as sm

    from alpha_validation.attribution import hac_lags

    y = np.asarray(series, dtype=float)
    columns = np.empty((len(y), 0)) if known is None else known.to_numpy(dtype=float)
    by = "" if known is None else _most(y, known)
    x = np.column_stack([np.ones(len(y)), columns])
    fit = sm.OLS(y, x).fit(
        cov_type="HAC", cov_kwds={"maxlags": hac_lags(len(y)), "use_correction": True}
    )
    spread = float(np.std(y))
    # Rounding dust has a t of its own, and it can be large.
    if not spread > 0 or float(np.std(fit.resid)) < _DUST * spread:
        return Line(0.0, 0.0, 1.0, 1.0 if spread > 0 else 0.0, by)
    t = float(fit.params[0] / fit.bse[0])
    explained = 1 - float(np.var(fit.resid)) / spread**2
    return Line(float(fit.params[0]), t, float(student.sf(t, fit.df_resid)), explained, by)


def _most(y: np.ndarray, known: pd.DataFrame) -> str:
    """The column that alone explains the largest share of the moves, with its direction."""
    links = {}
    for name in known.columns:
        x = known[name].to_numpy(dtype=float)
        if np.std(x) > 0 and np.std(y) > 0:
            links[str(name)] = float(np.corrcoef(x, y)[0, 1])
    if not links:
        return ""
    most = max(links, key=lambda name: abs(links[name]))
    return f"{OPPOSITE}{most}" if links[most] < 0 else most


def known_effects(
    values: Mapping[str, pd.DataFrame], open_: pd.DataFrame, close: pd.DataFrame, hold: int
) -> pd.DataFrame:
    """Both ends of each known ranking, less the group, before costs, held as long as the idea.

    Both ends are needed. With the top thirds alone, "little money traded" was found in every one of
    40 made-up markets without skill whose list, like ours, held only today's names.
    """
    found = {}
    for name, frame in values.items():
        for end, sign in (("top third", 1), ("bottom third", -1)):
            money = rank_money(sign * frame, hold, 0, close)
            found[f"{name}, {end}"] = read(money, open_, close, hold, 0.0, "day").gross
    return pd.DataFrame(found)


def corrected(p: Sequence[float], clean: Sequence[bool]) -> np.ndarray:
    """The corrected numbers, the clean ideas and the marked ones each in a list of their own.

    A marked idea was written when second looks were known. In one list, many versions of good ideas
    would loosen the line for the clean ones.
    """
    p, clean = np.asarray(p, dtype=float), np.asarray(clean, dtype=bool)
    found = np.full(len(p), np.nan)
    for mine in (clean, ~clean):
        if mine.any():
            found[mine] = false_discovery_control(p[mine], method="bh")
    return found


def alike(series: pd.DataFrame) -> np.ndarray:
    """A group number for each column: ideas whose daily series move together share one."""
    count = series.shape[1]
    if count < 2:
        return np.ones(count, dtype=int)
    values = series.to_numpy(dtype=float)
    moves = values - values.mean(axis=0)
    size = np.sqrt((moves**2).sum(axis=0))
    moves = np.divide(moves, size, out=np.zeros_like(moves), where=size > 0)
    apart = np.clip(1 - moves.T @ moves, 0, 2)  # a series that never moves is like no other
    np.fill_diagonal(apart, 0)
    tree = linkage(squareform(apart, checks=False), "average")
    return fcluster(tree, 1 - ALIKE_FROM, criterion="distance")


def chance(
    sharpe: float, groups: int, looks: int, years: tuple[float, float], halves: bool
) -> tuple[float, float]:
    """Of many hunts of this size with one real idea, the shares that name it, and a false one.

    Simulated with a fixed seed. `sharpe` is a year; `years` are those of the search and of the
    second look. With market halves the real idea is only linked, not equal, in the other half.
    """
    runs, looks = 4000, min(looks, groups)
    rng = np.random.default_rng(0)
    size = sharpe * (np.sqrt((1 + _HALVES_LINK) / 2) if halves else 1.0)
    block = max(1, min(runs, _BLOCK // groups))
    real = false = 0
    for start in range(0, runs, block):
        rows = min(block, runs - start)
        first, second = rng.standard_normal((2, rows, groups))
        first[:, 0] += size * np.sqrt(years[0])
        second[:, 0] += size * np.sqrt(years[1])
        taken = np.argsort(-first, axis=1)[:, :looks]
        above = np.take_along_axis(first, taken, 1) > 0
        p = np.where(above, norm.sf(np.take_along_axis(second, taken, 1)), 1.0)
        named = false_discovery_control(p, axis=1) <= COUNT_AT
        real += int((named & (taken == 0)).any(axis=1).sum())
        false += int((named & (taken != 0)).any(axis=1).sum())
    return real / runs, false / runs
