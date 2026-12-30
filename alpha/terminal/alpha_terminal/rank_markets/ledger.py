"""The one ledger row of a ranking call: of the model alone, or of a race of several.

Why it is built this way: both calls look at the same bars of the same group, so their rows must
name the group, the bars and the costs alike; else a try of one would not count beside the other.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from alpha_terminal.engine.repeats import settings_key
from alpha_terminal.lab import LabError
from alpha_terminal.rank_markets.report import OWN_LIST
from alpha_terminal.research.reading import look_key, record


def record_call(
    close: pd.DataFrame,
    data: dict,
    error: LabError | None = None,
    *,
    variants: int = 1,
    sharpes: Sequence[float] = (),
    more_options: dict | None = None,
) -> str:
    """One row a call, also when the lab gave no answer; that row counts as no try."""
    pct = data["commission_pct"]
    options = {k: data[k] for k in ("horizon", "seed", "commission_pct", "symbols")}
    options |= more_options or {}
    # The markets of a group change with the library, so for those the name of the group says which.
    asked = {k: options[k] for k in ("horizon", "seed", "commission_pct")}
    asked |= {"market": data["market"], "models": options.get("models")}
    asked |= {"symbols": data["symbols"]} if data["market"] == OWN_LIST else {}
    days = np.repeat(close.index.as_unit("s").asi8, close.shape[1])
    bars = pd.DataFrame({"ts": days, "close": close.to_numpy().ravel()})
    return record(
        "rank_markets",
        data["market"],
        {k: data[k] for k in ("bars_from", "bars_to", "bar_count")},
        options,
        look_key(bars, options),
        costs={"on": pct > 0, "pct": pct, "from": data["commission_from"]},
        variants=0 if error else variants,
        variant_sharpes=list(sharpes),
        labels=[*([] if pct > 0 else ["costs-off"]), *(["error"] if error else [])],
        error=str(error) if error else None,
        settings_key=settings_key("rank_markets", **asked),
    )
