"""The saved setups on the newest bar as a numeric table, so Home can draw "Matches today".

Why it is built this way: `home/matches.py` runs each rule once a scan and gives plain data; the
brief words it and this module stores it. The data library keeps numbers only, so the table is made
as `follow/table.py` makes its own: one row a setup on a made-up date (`RUN_EPOCH` plus the
row number in days), and each text as the name of a column that holds 1 on its row:
`n_<number>_<name>` and `m_<market>`. Their importer refuses an empty table and
would keep the one of yesterday, so with no saved setup the table is one row with `ideas` 0.
`left_out`, how many setups a scan that ran out of time did not reach, is a column only then.

The rows come in the order the widget draws them: matches first, one on an old bar after the others.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import pandas as pd

from alpha_terminal.engine.runs_table import RUN_EPOCH
from alpha_terminal.home.matches import SetupToday
from alpha_terminal.markets.tables import TableReceipt, column_name, write_table
from alpha_terminal.terminal_api import TerminalApi

TABLE = "alpha_matches"
TITLE = "Matches today"
NAME_CHARS = 60


def _place(one: SetupToday) -> int:
    """Matches first, those on an old bar after the others, then no match, then errors."""
    if one.error:
        return 3
    return int(one.stale) if one.match else 2


def matches_frame(found: Sequence[SetupToday], left_out: int = 0) -> pd.DataFrame:
    """One row a setup in the order Home draws them."""
    rows = []
    for number, one in enumerate(sorted(found, key=_place), start=1):
        rows.append(
            {
                "ideas": float(len(found)),
                "matches": -1.0 if one.error else float(one.match),
                "bar_day": pd.Timestamp(one.bar_day).timestamp() if one.bar_day else math.nan,
                "stale": float(one.stale),
                # The number keeps two names apart that the library would store alike.
                f"n_{number}_{one.name[:NAME_CHARS]}": 1.0,
                f"m_{column_name(one.symbol)}": 1.0,
            }
        )
    rows = rows or [{"ideas": 0.0}]
    index = [RUN_EPOCH + pd.Timedelta(days=number) for number in range(1, len(rows) + 1)]
    frame = pd.DataFrame(rows, index=pd.DatetimeIndex(index))
    return frame.assign(left_out=float(left_out)) if left_out else frame


def write_matches_table(
    api: TerminalApi, found: Sequence[SetupToday], left_out: int = 0
) -> TableReceipt:
    return write_table(api, TABLE, matches_frame(found, left_out), title=TITLE)
