"""How the walk-forward reads its inputs: what their engine refuses is read as a default.

Their walk-forward refuses a folds count below 1, a train share outside 0 to 1, an unknown metric,
an empty or unreadable grid and more than 500 combinations. Here nothing withholds a result, so
each such input is read as a default and one plain sentence says which. A fractional folds count
(2.5) is not cut to 2 as theirs is, because that would be a guess at what the user meant.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

from lse_terminal.backtest import research

from alpha_terminal.engine.state import note

DEFAULT_FOLDS = 4
DEFAULT_TRAIN = 0.7


@dataclass(frozen=True)
class Inputs:
    combos: list[dict[str, float]]
    folds: int
    train: float


def _read_folds(value: object) -> int:
    """A whole number of 1 or more; 2.5 is not read as 2, because that would be a guess."""
    if isinstance(value, int) and not isinstance(value, bool):
        whole = value
    elif isinstance(value, float) and value.is_integer():
        whole = int(value)
    else:
        whole = 0
    if whole >= 1:
        return whole
    note(f"folds was {value!r}; {DEFAULT_FOLDS} folds were used.")
    return DEFAULT_FOLDS


def _read_train(value: object) -> float:
    try:
        shown = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        shown = math.nan
    if 0.0 < shown < 1.0:
        return shown
    note(f"train was {value!r}; {DEFAULT_TRAIN} was used.")
    return DEFAULT_TRAIN


def _read_grid(params: dict | None) -> list[dict[str, float]]:
    grids: list[tuple[str, list[float]]] = []
    for name, spec in (params or {}).items():
        try:
            grids.append((str(name), research.expand_param_spec(str(spec))))
        except ValueError as error:
            note(f"The grid for {name} could not be read ({error}); that name was left out.")
    if not params:
        note(
            "No parameter grid: one variant was run, so the overfitting probability is not "
            "computed."
        )
    names = [name for name, _ in grids]
    return [
        dict(zip(names, values, strict=True))
        for values in itertools.product(*(v for _, v in grids))
    ]


def read_inputs(params: dict | None, folds: object, train: object, metric: object) -> Inputs:
    """What their engine refuses is read as a default, each with one note."""
    if metric != "netProfit":
        note(
            "Variants are ranked by Sharpe, a risk-adjusted measure; "
            f'the metric "{metric}" is not used for ranking.'
        )
    return Inputs(_read_grid(params), _read_folds(folds), _read_train(train))
