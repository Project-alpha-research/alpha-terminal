"""The split itself: slopes on the parts, what each part earned, and what is left.

Why it is built this way: the regression and its Newey-West errors (1987, Econometrica 55(3)) are
the carried `alpha_validation.factor_attribution`. With a constant in it, slope x mean of each part
and the constant add up to the mean of the run exactly, so the amounts are a true split of the
return.
The carried function refuses parts that move too much alike and too few days. Here that is no end:
the last part is left out and named, and the rest is tried again on all the days it has.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from alpha_core import DataError


def split(strategy: np.ndarray, parts: np.ndarray, names: Sequence[str], per_year: int) -> dict:
    """`parts` has one column a name. Every amount is a fraction a year, not compounded."""
    # Imported here: statsmodels loads slowly, and starting the terminal must stay light.
    from alpha_validation.factor_attribution import factor_attribution

    strategy, parts = np.asarray(strategy, dtype="float64"), np.asarray(parts, dtype="float64")
    found = factor_attribution(strategy, parts, periods_per_year=per_year, factor_names=names)
    means = parts.mean(axis=0) * per_year
    return {
        "parts": [
            {
                "name": row["name"],
                "slope": row["beta"],
                "range": tuple(row["ci95"]),
                "earned": float(row["beta"] * mean),
            }
            for row, mean in zip(found["factors"], means, strict=True)
        ],
        "left": found["alpha_annual"],
        "range": tuple(found["alpha_ci95_annual"]),
        "total": float(strategy.mean() * per_year),
        "n": found["n"],
    }


def split_until_it_fits(
    table: pd.DataFrame, per_year: int, fewest: int = 1
) -> tuple[dict | None, list[tuple[str, str]]]:
    """Split the first column of `table` on the others; the last part goes first when it must.

    The answer is the split (`None` when not even `fewest` parts can be read) and the parts left
    out, each with the reason. Each try uses all rows on which the parts still in it have a value.
    """
    names = list(table.columns[1:])
    gone: list[tuple[str, str]] = []
    while len(names) >= fewest:
        rows = table[[table.columns[0], *names]].dropna()
        try:
            found = split(rows.iloc[:, 0].to_numpy(), rows[names].to_numpy(), names, per_year)
        except DataError as error:
            gone.append((names.pop(), str(error)))
        else:
            return {**found, "rows": rows}, gone
    return None, gone
