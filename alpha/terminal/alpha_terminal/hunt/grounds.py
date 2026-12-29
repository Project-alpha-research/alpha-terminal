"""The groups of markets the hunt searches: where their bars come from and how they are split.

Stocks and funds are the daily lists of the bars library. Small stocks are its weekly list. Coins
come from files on this computer that also hold the coins that left Binance, so they are the one
ground without survivors only. What a reader has to know about a ground stands here, in `about`,
and every text of the hunt takes it from here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from alpha_terminal.hunt.reading import HIGH_COST, LOW_COST
from alpha_terminal.local_data import LocalDataError
from alpha_terminal.research import bars_store, crypto_wide
from alpha_terminal.research.bars_store import BarsStoreError
from alpha_terminal.text import alike

SURVIVORS = (
    "These are today's markets only. Those that went under are missing (survivors only), so "
    "results look better than life was."
)
SMALL_FIRST = "Smaller stocks that failed are missing from this list, and that flatters them most."
COINS_MISSING = (
    "Only pairs that began on Binance by August 2020; coins born later are missing. "
    "Small coins cost more in life; we have no measured spread."
)


@dataclass(frozen=True)
class Ground:
    """A group of markets, how it is split, and what its ideas are read against."""

    name: str
    asset_class: str
    split_markets: bool
    cost: float = LOW_COST  # percent a side
    against: dict[str, str] = field(default_factory=lambda: {"rank": "day", "when": "day"})
    library: tuple[str, ...] = ("us-equities", "multi")  # the markets of the records that fit
    words: str = ""
    first: str = ""  # stands at the top of every text on this ground
    coins: bool = False
    typed: tuple[str, ...] = ()  # what people call it, beside its name and `words`

    def __post_init__(self) -> None:
        object.__setattr__(self, "words", self.words or self.name)

    @property
    def market(self) -> str:
        """The key of the run ledger that the panel tests on this group use too."""
        return f"PANEL:{self.asset_class}|1d"

    @property
    def split(self) -> str:
        return (
            "split by years and by halves of the markets"
            if self.split_markets
            else ("split by years only")
        )

    def load(self) -> object:
        if not self.coins:
            return bars_store.load_panel(asset_class=self.asset_class)
        try:
            return crypto_wide.wide_panel()
        except LocalDataError as error:
            raise BarsStoreError(str(error)) from error

    def _facts(self) -> crypto_wide.WideFacts:
        try:
            return crypto_wide.wide_facts()
        except LocalDataError as error:
            raise BarsStoreError(str(error)) from error

    def _rows(self) -> list[dict]:
        small = self.asset_class == bars_store.SMALL
        return [
            row
            for row in (bars_store.index(bars_store.SMALL) if small else bars_store.index())
            if (small or row.get("asset_class") == self.asset_class)
            and row.get("rows", 0) >= bars_store.MIN_DAYS
        ]

    def symbols(self) -> list[str]:
        """The markets `load` gives, from the index alone."""
        if self.coins:
            return list(self._facts().names)
        return [row["symbol"] for row in self._rows()]

    def days(self) -> pd.DatetimeIndex:
        """About the days `load` gives. The index knows how many there are and not which."""
        if self.coins:
            return self._facts().days
        most = max((row["rows"] for row in self._rows()), default=0)
        return pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=most)

    def frames(self) -> tuple[str, ...]:
        """The frames this ground has beside the prices and the volume."""
        try:
            return self._facts().trades if self.coins else ()
        except BarsStoreError:
            return ()

    def held(self, count: int) -> str:
        """How many markets there are, and in what."""
        place = "files of the coins hold" if self.coins else "bars library holds"
        return f"The {place} {count} {self.words}"

    def about(self) -> str:
        """What is missing from this ground, in the words every text ends with."""
        if not self.coins:
            return SURVIVORS
        try:
            facts = self._facts()
        except BarsStoreError:
            return COINS_MISSING
        return (
            f"{facts.left} of these {len(facts.names)} coins left Binance, and their last fall "
            f"counts. {COINS_MISSING}"
        )


GROUNDS = {
    "stocks": Ground("stocks", "stock", split_markets=True, typed=("stock", "shares", "us stocks")),
    # The rule for halves would put all bond funds in one of them, so a bond idea could never be
    # looked at twice. With so few markets a moment is read against their average.
    "funds": Ground(
        "funds",
        "etf",
        split_markets=False,
        against={"rank": "day", "when": "average"},
        library=("multi", "futures"),
        typed=("etf", "etfs"),
    ),
    "coins": Ground(
        "coins", crypto_wide.FOLDER, split_markets=True, library=("crypto", "multi"), coins=True
    ),
    "small": Ground(
        "small",
        bars_store.SMALL,
        split_markets=True,
        cost=HIGH_COST,
        words="small stocks",
        first=SMALL_FIRST,
    ),
}


def ground_of(word: object) -> Ground | None:
    """The ground that a typed word means. Only the whole word counts: no part of it is guessed."""
    asked = alike(str(word))
    return next((g for g in GROUNDS.values() if asked in (g.name, g.words, *g.typed)), None)
