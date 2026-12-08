"""`alpha-terminal scan`: put the Home board and the tables it reads on the running terminal.

Why it is built this way: one command makes the board current first (`seed_home`), then writes
each table, so the board never draws tables its own version does not know. Later orders add bars
and readings as further steps of `scan`. A table is stamped with the last completed UTC day, since
the day still forming is never read.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from alpha_terminal.home.seed import SeedResult, seed_home
from alpha_terminal.home.tables import TableReceipt, write_table
from alpha_terminal.home.universe import build_universe, universe_table
from alpha_terminal.terminal_api import TerminalApi


class ScanError(RuntimeError):
    """The scan has nothing to read."""


@dataclass
class ScanReport:
    seed: SeedResult
    markets: int
    tables: dict[str, TableReceipt]
    skipped: list[str]


def last_completed_day(now: datetime) -> pd.Timestamp:
    """The UTC day before the day that holds `now`, as a naive midnight."""
    if now.tzinfo is None:
        raise ValueError("`now` needs a time zone; a UTC day cannot be told from a naive time.")
    today = pd.Timestamp(now.astimezone(UTC).date())
    return today - pd.Timedelta(days=1)


def scan(api: TerminalApi, *, now: datetime | None = None, state: Path | None = None) -> ScanReport:
    seed = seed_home(api, state)
    universe = build_universe(api)
    if not universe.markets:
        raise ScanError("No market to read: your watchlist and the default list are empty.")
    day = last_completed_day(now if now is not None else datetime.now(UTC))
    receipt = write_table(
        api,
        "alpha_universe",
        universe_table(universe.markets, day),
        title="Home: markets read",
    )
    return ScanReport(
        seed=seed,
        markets=len(universe.markets),
        tables={receipt.name: receipt},
        skipped=list(universe.skipped),
    )
