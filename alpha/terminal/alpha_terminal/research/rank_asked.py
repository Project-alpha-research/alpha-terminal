"""What the caller of `rank_account` asked for: the settings and the markets, checked.

Why it is built this way: a wrong setting or a list that is too short must be one sentence before
the factor runs or a row is written, so all of it is looked at here and the booking can trust what
it gets. A size is a number of names or a part of the names ranked on the day, because "the
top 10%" is another number of seats on each day.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from numbers import Integral, Real

from alpha_terminal.engine.data_flags import panel_faults
from alpha_terminal.markets.universe import WEEKEND_DROPPED
from alpha_terminal.research import bars_store, panel_stats
from alpha_terminal.research.panel_report import WIDE
from alpha_terminal.research.panel_test import PanelTestError, part_of
from alpha_terminal.research.rank_report import LEAST_BARS, left_out
from alpha_terminal.setup_lab.load import not_in_a_ranking

LONG_LIST = 12  # a longer list of markets is named by its hash


@dataclass(frozen=True)
class _Size:
    """A number of names, or a part of the names ranked on the day."""

    amount: float
    percent: bool

    def of(self, ranked: int) -> int:
        if not self.percent:
            return int(self.amount)
        return max(1, math.floor(ranked * self.amount / 100 + 0.5))

    def __str__(self) -> str:
        return f"{self.amount:g}%" if self.percent else str(int(self.amount))


@dataclass(frozen=True)
class Settings:
    buy: _Size
    hold: _Size
    every: int
    sleeves: int
    no_trade: float  # percent of a seat
    max_per_sector: int | None = None  # new names of one sector in a sleeve

    def seats(self, ranked: int) -> int:
        return self.buy.of(ranked)

    def band(self, ranked: int) -> int:
        return max(self.hold.of(ranked), self.seats(ranked))

    def narrow(self, ranked: int) -> bool:
        return self.hold.of(ranked) < self.seats(ranked)

    def shown(self) -> dict:
        shown = {**asdict(self), "buy": str(self.buy), "hold": str(self.hold)}
        if self.max_per_sector is None:  # a call without the limit keeps the look key it had
            del shown["max_per_sector"]
        return shown


def _whole(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= 1


def _size(value: object, name: str) -> _Size:
    if _whole(value):
        return _Size(int(value), False)
    found = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*%\s*", value) if isinstance(value, str) else None
    if found and 0 < float(found[1]) <= 100:
        return _Size(float(found[1]), True)
    raise PanelTestError(
        f'Give {name} as a whole number of names, such as 20, or as a part of them, such as "10%".'
    )


def settings_of(
    buy: object,
    hold: object,
    every: object,
    sleeves: object,
    no_trade: object,
    max_per_sector: object = None,
) -> tuple[Settings, list[str]]:
    """The settings as they are used, and the sentence about a band that was too narrow."""
    first, band = _size(buy, "buy"), _size(hold, "hold")
    if not _whole(every):
        raise PanelTestError("Give every as a whole number of bars, 1 or more.")
    if not _whole(sleeves) or sleeves > every:
        raise PanelTestError(f"Give sleeves as a whole number from 1 to every ({every}).")
    if not isinstance(no_trade, Real) or not (math.isfinite(no_trade) and no_trade >= 0):
        raise PanelTestError("Give no_trade as a percentage of a seat, 0 or more.")
    if max_per_sector is not None:
        if not _whole(max_per_sector):
            raise PanelTestError("max_per_sector must be a whole number of names from 1.")
        max_per_sector = int(max_per_sector)
    notes = []
    if first.percent == band.percent and band.amount < first.amount:
        notes = [f"hold ({band}) is below buy ({first}), so it is read as {first}."]
        band = first
    settings = Settings(first, band, int(every), int(sleeves), float(no_trade), max_per_sector)
    return settings, notes


@dataclass(frozen=True)
class Markets:
    panel: object
    market: str  # the ledger's market
    classes: tuple[str, ...]
    own: list[str] | None  # the list the caller chose
    missing: list[str]
    short: list[str]  # asked for by the caller, but with too few bars
    faults: dict[str, list[dict]]  # jumps and gaps, on each market's own bars
    files: str = ""  # the sentence on named markets that only My Data has


def _group(asset_class: str, panel: object) -> Markets:
    if asset_class == WIDE:
        raise PanelTestError(f'rank_account does not hold "{WIDE}"; use asset_class="crypto".')
    if panel is None:
        panel = bars_store.load_panel(asset_class=asset_class)
    count = len(panel.close.columns)
    if count < panel_stats.MIN_MARKETS:
        raise PanelTestError(
            f"The panel holds {count} markets; a rank needs at least {panel_stats.MIN_MARKETS}."
        )
    missing, faults = list(getattr(panel, "missing", ())), panel_faults(panel.close)
    return Markets(panel, f"PANEL:{asset_class}|1d", (asset_class,), None, missing, [], faults)


def _own_list(symbols: Sequence[str], asset_class: str, panel: object) -> Markets:
    if isinstance(symbols, str):
        raise PanelTestError('Give symbols as a list, such as ["XLK", "XLE", "XLF"].')
    asked = list(dict.fromkeys(symbols))
    if panel is None:
        panel = bars_store.load_panel(symbols=asked, min_days=LEAST_BARS)
    # Sorted: the same list in another order is the same look, and the data hash follows the order.
    held = sorted(symbol for symbol in asked if symbol in panel.close.columns)
    short = [symbol for symbol in asked if symbol in getattr(panel, "short", ())]
    missing = [symbol for symbol in asked if symbol not in held and symbol not in short]
    known = {m.symbol: m for m in getattr(panel, "markets", ())}
    classes = {s: known[s].asset_class if s in known else asset_class for s in held}
    listed = [symbol for symbol in held if classes[symbol] in WEEKEND_DROPPED]
    days: object = slice(None)
    if listed and "crypto" in classes.values():
        # An order of a Friday would find no stock price on Saturday.
        days = panel.close[listed].notna().any(axis=1)
    text = "+".join(held)
    if len(held) > LONG_LIST:
        text = f"list-{hashlib.sha256(text.encode()).hexdigest()[:8]}"
    # Before the days of the coins are taken away: Friday to Monday is no one-day move of a coin.
    faults = panel_faults(panel.close[held])
    names = tuple(sorted(set(classes.values())))
    part = part_of(panel, days, held)
    if known:  # a factor may pair the markets with the price columns by their place
        object.__setattr__(part, "markets", tuple(known[s] for s in held if s in known))
    files = not_in_a_ranking(missing)
    return Markets(part, f"PANEL:{text}|1d", names, held, missing, short, faults, files)


def markets_of(
    asset_class: str, symbols: Sequence[str] | None, panel: object, settings: Settings
) -> Markets:
    """The markets to rank: one group of the library, or the caller's own list."""
    if symbols is None:
        markets = _group(asset_class, panel)
    else:
        markets = _own_list(symbols, asset_class, panel)
    count = len(markets.panel.close.columns)
    if count <= settings.seats(count):
        said = (
            f"There are {count} markets for {settings.seats(count)} seats; "
            "give more markets than seats, or a smaller buy."
        )
        lacks = [*left_out(markets.missing, markets.short), markets.files]
        raise PanelTestError(" ".join(filter(None, [said, *lacks])))
    return markets
