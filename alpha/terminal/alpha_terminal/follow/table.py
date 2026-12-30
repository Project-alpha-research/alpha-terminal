"""The followed ideas as a numeric table in the data library, so Home can draw them.

Why it is built this way: a Home widget has no network and reads only `lse.mydata.rows`, so it
could not use a route of ours that serves the names as JSON; the table is the only way, and the
smaller one. It keeps numbers only, one row per day. So each idea sits on a date that is a key
(`RUN_EPOCH` plus its place in the table), never a time; its name is a column name
(`n_<number>_<name>`, 1.0 on its row) and so is its market (`m_<market>`), as in
`engine.runs_table`. The library stores column names in lower case, with `_` for a space, so
`x_<number>_<the name as UTF-8 in hex>` carries the name whole; Home shows that one.

After the last unfollow there is one row with `following` 0: an empty table is refused by the
library, and the old ideas would then stay on Home.

Every figure is what `followed()` prints. The widget draws the rows in the order given here.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import pandas as pd

from alpha_terminal.engine.run_store import RunStoreError, load_result
from alpha_terminal.engine.runs_table import RUN_EPOCH
from alpha_terminal.follow.book import active, journal, newest_seen, paper_returns
from alpha_terminal.follow.show import usual_range
from alpha_terminal.markets.tables import TableReceipt, column_name, write_table
from alpha_terminal.terminal_api import TerminalApi

TABLE = "alpha_follows"
TITLE = "Followed ideas"
POSITION_CODES = {"long": 1.0, "short": -1.0, "none": 0.0}


def _range(plan: Mapping, days: int) -> tuple[float, float]:
    """The backtest's own range for `days` days; not numbers when its result cannot be read."""
    try:
        history = load_result(plan["result_sha256"] or "")["returns"]
    except RunStoreError:
        return math.nan, math.nan  # `followed()` gives the reason
    return usual_range(history, days) or (math.nan, math.nan)


def _values(rows: Sequence[Mapping], plan: Mapping) -> dict[str, float]:
    """The figures of one idea; before its first new day there is nothing to show but a 0."""
    returns = paper_returns(rows, plan["follow"])
    values = {
        "following": 1.0,
        "days": float(len(returns)),
        "costs_on": float(plan["options"]["commission_pct"] > 0),
    }
    if not returns:
        return values
    day, seen = list(newest_seen(rows, plan["follow"]).items())[-1]
    low, high = _range(plan, len(returns))
    # No number where `followed()` says "not known"; the widget draws a dash.
    position = math.nan if plan.get("hides_open") else POSITION_CODES.get(seen.position, math.nan)
    if seen.names:  # an idea of the edge hunt holds many markets, and it only buys
        position = 1.0
    return values | {
        "position": position,
        "paper_pct": (math.prod(1 + ret for ret in returns) - 1) * 100,
        "low_pct": low * 100,
        "high_pct": high * 100,
        "last": float(day.replace("-", "")),
    }


def follows_frame(rows: Sequence[Mapping]) -> pd.DataFrame:
    """One row per followed idea, those with a position now first."""
    ideas = [(plan, _values(rows, plan)) for plan in active(rows)]
    ideas.sort(key=lambda idea: idea[1].get("position") not in (1.0, -1.0))
    lines = [
        values
        # The library's own spelling, so that two spellings of one market share a column.
        | {f"m_{column_name(plan['symbol'])}": 1.0, f"n_{number}_{plan['name']}": 1.0}
        | {f"x_{number}_{plan['name'].encode().hex()}": 1.0}
        for number, (plan, values) in enumerate(ideas, start=1)
    ] or [{"following": 0.0}]
    days = [RUN_EPOCH + pd.Timedelta(days=number) for number in range(1, len(lines) + 1)]
    return pd.DataFrame(lines, index=pd.DatetimeIndex(days))


def write_follows_table(api: TerminalApi) -> TableReceipt | None:
    """Write the table; `None` when nothing was ever followed. `JournalError` when unreadable."""
    rows, _ = journal().read()  # the update of the same scan has said what is wrong with a line
    if not rows:
        return None
    return write_table(api, TABLE, follows_frame(rows), title=TITLE)
