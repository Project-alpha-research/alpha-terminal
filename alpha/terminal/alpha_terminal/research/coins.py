"""Which coins left Binance, how far they had fallen, and the daily bars of one coin.

Why it is built this way: a test on today's coins alone sees survivors only, so the coins that left
are named here and load like any other market. The counts come from the panel itself and never from
a text that can grow old. The answer is text, because the assistant prints it.
"""

from __future__ import annotations

from collections.abc import Mapping
from difflib import get_close_matches

import numpy as np
import pandas as pd

from alpha_terminal.local_data import LocalDataError
from alpha_terminal.research.crypto_wide import (
    FIELDS,
    LEFT,
    MERGED,
    MERGED_WORD,
    OLD_LUNA,
    TRADING,
    UNIT_CHANGES,
    Coin,
    WidePanel,
    wide_panel,
)

QUOTE = "USDT"
NAMED = 25  # the text stays short enough for the assistant to quote it whole
NOT_DEAD = "A coin that left Binance can still trade elsewhere."


def _short(name: str) -> str:
    """The coin without its quote. "/USD" goes only with its slash: BUSD and TUSD are coins."""
    return name.strip().upper().removesuffix("/USD").replace("/", "").removesuffix(QUOTE)


def _find(name: str, coins: Mapping[str, Coin]) -> str:
    """The coin of a name. A coin's own name comes before an earlier name of another: LUNA."""
    names = {_short(old): coin for coin, about in coins.items() for old in about.earlier_names}
    names |= {_short(coin): coin for coin in coins}
    asked = _short(name)
    if asked in names:
        return names[asked]
    near = get_close_matches(asked, sorted(names), n=3, cutoff=0.5)
    said = f"Near names: {', '.join(near)}." if near else "No name is near it."
    raise LocalDataError(f"No coin {name.strip()[:20]} in these files. {said}")


def _renamed(coin: str, about: Coin) -> tuple[str, ...]:
    """Its earlier names. The old LUNA has none: its pair's name went to another coin."""
    return () if coin == OLD_LUNA else about.earlier_names


def _bars(panel: WidePanel, coin: str) -> pd.DataFrame:
    return pd.DataFrame({name: getattr(panel, name)[coin] for name in FIELDS}).dropna(how="all")


def _facts(coin: str, coins: Mapping[str, Coin]) -> str:
    """State, last day, earlier names and unit, in sentences."""
    about = coins[coin]
    last = f"{about.last:%Y-%m-%d}"
    lines = {
        TRADING: [f"It still traded on the last day of the files, {last}."],
        LEFT: [f"It left Binance; its last day there is {last}. {NOT_DEAD}"],
        MERGED_WORD: [
            f"It went into {MERGED.get(coin)}, which already traded; its last day is {last}."
        ],
    }[about.state]
    renamed = _renamed(coin, about)
    if renamed:
        lines.append(f"Earlier names: {', '.join(renamed)}.")
    if renamed or coin in UNIT_CHANGES:
        lines.append("Its older prices are in the new unit.")
    if coin == OLD_LUNA:
        lines.append(
            f"It traded as {', '.join(about.earlier_names)}, now the name of another coin."
        )
    if coin != OLD_LUNA and OLD_LUNA in coins and coin in coins[OLD_LUNA].earlier_names:
        lines.append(f"The coin that had this name before is another one: {OLD_LUNA}.")
    return " ".join(lines)


def _price(value: float) -> str:
    """Four digits that count, without an exponent: coins cost from 0.00001 to 100,000."""
    if value >= 1000:
        return f"{value:,.0f}"
    return np.format_float_positional(value, precision=4, fractional=False, trim="-")


def _fall(close: pd.Series) -> str:
    """From the highest close to the last; a rounded 100% would say that nothing was left."""
    close = close.dropna()
    fall = 100 * (1 - close.iloc[-1] / close.max())
    return "more than 99.9%" if 99.9 < fall < 100 else f"{fall:.1f}".removesuffix(".0") + "%"


def _end_lines(panel: WidePanel) -> str:
    day = panel.close.index[-1]
    return (
        "Pairs that began on Binance by August 2020; coins born later are missing. "
        f"The files end on {day.day} {day:%B %Y}."
    )


def _year_ends(close: pd.DataFrame) -> str:
    ends = close.groupby(close.index.year).tail(1).notna().sum(axis=1)
    parts = []
    for day, count in ends.items():
        early = "" if (day.month, day.day) == (12, 31) else f" (to {day.day} {day:%B})"
        parts.append(f"{day.year}: {count}{early}")
    return ", ".join(parts)


def _overview(panel: WidePanel) -> str:
    found, days = panel.coins, panel.close.index
    states = [about.state for about in found.values()]
    renamed = {coin: names for coin, about in found.items() if (names := _renamed(coin, about))}
    later = sum(found[coin].state == LEFT for coin in renamed)
    left = sorted(
        (coin for coin, about in found.items() if about.state == LEFT),
        key=lambda coin: (found[coin].last, coin),
        reverse=True,
    )
    lines = [
        f"{len(found)} coins against {QUOTE} on Binance, {days[0]:%Y-%m-%d} to "
        f"{days[-1]:%Y-%m-%d}: {states.count(TRADING)} still trade, {states.count(LEFT)} left, "
        f"{states.count(MERGED_WORD)} merged.",
        f"Pairs that got a new name: {sum(map(len, renamed.values()))}, each in one column with "
        f"the new one, in the new unit; {later} of these coins left later.",
    ]
    lines += [
        f"{coin} went into {MERGED[coin]}, which already traded."
        for coin, about in found.items()
        if about.state == MERGED_WORD
    ]
    lines.append(f"Coins with a bar on the last day of the year: {_year_ends(panel.close)}.")
    if left:
        lines.append(f"Coins that left, the newest first. {NOT_DEAD}")
        lines.append("Last day, and the fall from the highest close to the last close:")
    lines += [
        f"{coin}: {found[coin].last:%Y-%m-%d}, {_fall(panel.close[coin])}" for coin in left[:NAMED]
    ]
    if len(left) > NAMED:
        lines.append(f"and {len(left) - NAMED} more")
    return "\n".join([*lines, _end_lines(panel)])


def _one(panel: WidePanel, coin: str) -> str:
    about, close = panel.coins[coin], _bars(panel, coin)["close"]
    missed = close.index.to_series().diff().dt.days.sub(1).fillna(0)
    longest = int(missed.max())
    gap = f"{longest} day{'' if longest == 1 else 's'}"
    if longest:
        gap += f", after {missed.idxmax() - pd.Timedelta(days=longest + 1):%Y-%m-%d}"
    return "\n".join(
        [
            f"{coin}: {about.first:%Y-%m-%d} to {about.last:%Y-%m-%d}.",
            _facts(coin, panel.coins),
            f"Highest close: {_price(close.max())} on {close.idxmax():%Y-%m-%d}. "
            f"Last close: {_price(close.iloc[-1])}. Fall between them: {_fall(close)}.",
            f"Longest stretch without a bar: {gap}.",
            _end_lines(panel),
        ]
    )


def coins(name: str | None = None) -> str:
    """All coins in counts, with those that left; or one coin by any of its names."""
    panel = wide_panel()
    return _overview(panel) if name is None else _one(panel, _find(name, panel.coins))


def load_coin(name: str, panel: WidePanel | None = None) -> pd.DataFrame:
    """The daily bars of one coin in the shape of `setup_lab.load_bars`; days without one are out.

    A caller that reads many coins hands in one `wide_panel()`, because each load takes a moment.
    In `setup_lab`, write the symbol with a slash ("XMR/USDT"), or it is read as a stock.
    """
    panel = wide_panel() if panel is None else panel
    coin = _find(name, panel.coins)
    frame = _bars(panel, coin)
    bars = frame.reset_index(drop=True)
    bars.insert(0, "ts", frame.index.as_unit("s").asi8)
    bars.attrs["note"] = (
        f"Data: {coin}, {len(bars)} daily bars from files on this computer (Binance). "
        f"{_facts(coin, panel.coins)}"
    )
    return bars
