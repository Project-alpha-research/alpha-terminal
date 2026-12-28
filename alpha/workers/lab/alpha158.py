"""Qlib's own Alpha158: the 158 features of one market, worked out by the installed Qlib code.

Carried from Project-ALPHA (`workers/qlib/upstream_alpha158.py`, feature recipe 3). Nothing here
writes a feature formula: the names and the expression texts come from Qlib's `Alpha158` handler,
Qlib's `parse_field` reads them and Qlib's operators do the sums. We only hand Qlib the bars, as an
in-memory leaf in the place of its data folder, so no provider and no `qlib.init` are needed.
Changed from the carried file: numpy in the place of polars, and a market is laid on its own list's
days by the caller.

Qlib has no volume-weighted price from us. The day's typical price `(high + low + close) / 3`
stands in for it, and only the feature VWAP0 reads it.
"""

from __future__ import annotations

import hashlib
import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from qlib.contrib.data.handler import Alpha158
from qlib.data import ops
from qlib.data.base import Expression
from qlib.utils import parse_field

BAR_FIELDS = ("open", "high", "low", "close", "volume")


def alpha158_config() -> tuple[list[str], list[str]]:
    """Qlib's expression texts and names, in Qlib's order."""
    # `get_feature_config` reads no instance state, so a handler that loads nothing is enough.
    fields, names = Alpha158.__new__(Alpha158).get_feature_config()
    if len(fields) != 158 or len(set(names)) != 158:
        raise RuntimeError("The installed Qlib does not define the 158 features of Alpha158.")
    return list(fields), list(names)


class _Leaf(Expression):
    """One raw column of one market; Qlib owns every operator above it."""

    def __init__(self, identity: str, field: str, values: pd.Series) -> None:
        self.identity, self.field, self.values = identity, field, values

    def __str__(self) -> str:
        # Qlib keys its cache on this text, so it carries the hash of the market's bars.
        return f"Alpha158Leaf[{self.identity}:${self.field}]"

    def _load_internal(self, instrument: str, start: int, end: int, *args: object) -> pd.Series:
        return self.values.loc[start:end].copy()

    def get_longest_back_rolling(self) -> int:
        return 0

    def get_extended_window_size(self) -> tuple[int, int]:
        return (0, 0)


class _Operators:
    """Qlib's operator registry, with `Feature` resolved to this market's leaves."""

    def __init__(self, registry: Any, leaves: Mapping[str, _Leaf]) -> None:
        self._registry, self._leaves = registry, leaves

    def Feature(self, name: str) -> _Leaf:  # noqa: N802  (the name `parse_field` writes)
        return self._leaves[name]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._registry, name)


def alpha158(bars: Mapping[str, np.ndarray]) -> np.ndarray:
    """(days, 158) float32 features of one market; a day with no bar holds NaN and stays NaN.

    A value on row t reads rows up to t only. Qlib's own window count is asked to confirm it.
    """
    fields, names = alpha158_config()
    registry = ops.OpsWrapper()
    registry.register(ops.OpsList)
    # float32, because that is what a Qlib data folder holds.
    stored = {name: np.asarray(bars[name], dtype=np.float32) for name in BAR_FIELDS}
    typical = (np.asarray(bars["high"]) + bars["low"] + bars["close"]) / 3.0
    stored["vwap"] = typical.astype(np.float32)
    digest = hashlib.sha256()
    for values in stored.values():
        digest.update(values.tobytes())
    identity = digest.hexdigest()
    days = len(typical)
    leaves = {name: _Leaf(identity, name, pd.Series(v)) for name, v in stored.items()}
    operators = _Operators(registry, leaves)
    out = np.empty((days, len(names)), dtype=np.float32)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        for column, (field, name) in enumerate(zip(fields, names, strict=True)):
            # Qlib's own way to read its fixed expression texts.
            expression = eval(parse_field(field), {"__builtins__": {}, "Operators": operators})
            if expression.get_extended_window_size()[1] != 0:
                raise RuntimeError(f"The Qlib feature {name} reads later bars.")
            out[:, column] = expression.load(identity, 0, days - 1, "day").to_numpy(np.float32)
    out[~np.isfinite(stored["close"])] = np.nan
    return out
