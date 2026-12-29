"""How the walk-forward reads its inputs: what their engine refuses is read as a default.

Their walk-forward refuses a folds count below 1, a train share outside 0 to 1, an unknown metric,
an empty or unreadable grid and more than 500 combinations. Here nothing withholds a result, so
each such input is read as a default and one plain sentence says which. A fractional folds count
(2.5) is not cut to 2 as theirs is, because that would be a guess at what the user meant.

A name in the grid that the script does not read is no setting: its values run the same rule again,
which would count tries that nobody made. Only a run can tell, so that is read after the variants.

`lists_as_text` is for the grid of versions, where a list that cannot be read is an error.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from numbers import Real

from lse_terminal.backtest import research

from alpha_terminal.engine.settings_read import name_list, reads_line
from alpha_terminal.engine.state import note

DEFAULT_FOLDS = 4
DEFAULT_TRAIN = 0.7
_NO_GRID = "No parameter grid: one variant was run, so the overfitting probability is not computed."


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
        note(_NO_GRID)
    names = [name for name, _ in grids]
    return [
        dict(zip(names, values, strict=True))
        for values in itertools.product(*(v for _, v in grids))
    ]


def _is_number(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def lists_as_text(grid: object) -> object:
    """The grid with each list or tuple of numbers in the text form, "1,2"; the rest as it is.

    One form for both, so that the ledger knows the same grid again and counts its tries once.
    """
    if not isinstance(grid, Mapping):
        return grid
    read = dict(grid)
    for name, values in grid.items():
        if isinstance(values, list | tuple):
            if not values or not all(map(_is_number, values)):
                raise ValueError('Give the values as "1,2,3" or [1, 2, 3].')
            read[name] = ",".join(f"{value:.12g}" for value in values)
    return read


def _changes_nothing(name: str, combos: list[dict[str, float]], marks: list[bytes]) -> bool:
    """Whether no two variants that differ only in `name` have different returns."""
    found: dict[tuple, bytes] = {}
    return all(
        found.setdefault(tuple(v for k, v in combo.items() if k != name), mark) == mark
        for combo, mark in zip(combos, marks, strict=True)
    )


def real_settings(
    combos: list[dict[str, float]],
    marks: list[bytes],
    settings_of: Callable[[dict], dict | None],
) -> list[str]:
    """The names of the grid without those the script does not read, which one note names.

    `marks` tells the returns of the variants apart and is empty for one that failed; one or more
    ran. The script runs once more only when a name changed nothing: a real setting can do that too.
    That run is of the first variant that ran, because a failed one may stop before it reads all.
    """
    names = list(combos[0])
    suspect = [name for name in names if _changes_nothing(name, combos, marks)]
    if not suspect:
        return names
    seen = settings_of(next(c for c, mark in zip(combos, marks, strict=True) if mark))
    if seen is None or not (unread := [name for name in suspect if name not in seen]):
        return names
    real = [name for name in names if name not in unread]
    whose = "its" if len(unread) == 1 else "their"
    note(
        f"The script has no setting named {name_list(unread)}, so {whose} values were left out. "
        f"{reads_line(dict.fromkeys([*seen, *real]))}"
    )
    if not real:
        note(_NO_GRID)
    return real


def read_inputs(params: dict | None, folds: object, train: object, metric: object) -> Inputs:
    """What their engine refuses is read as a default, each with one note."""
    if metric != "netProfit":
        note(
            "Variants are ranked by Sharpe, a risk-adjusted measure; "
            f'the metric "{metric}" is not used for ranking.'
        )
    return Inputs(_read_grid(params), _read_folds(folds), _read_train(train))
