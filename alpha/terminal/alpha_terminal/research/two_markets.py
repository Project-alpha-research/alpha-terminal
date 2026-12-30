"""Two markets beside each other: their ratio, whether its extremes came back, and who leads.

Example prompt: "How do gold and silver move beside each other, and does one lead?"

Why it is built this way: the figures come from `pair` and `market_links`; the bars, the calm and
falling days and their sentences are those of `correlations`, so both calls say the same of the same
two markets. This module writes the rest of the text and records the look. No rule is tested and no
trade is made, so the ledger row holds no try. Each share and each link stands beside what random
copies give, because a ratio without any pull also comes back often.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from alpha_terminal.engine.clean import contracts_note, lookup
from alpha_terminal.engine.data_flags import fault_lines
from alpha_terminal.engine.repeats import settings_key
from alpha_terminal.markets.universe import WEEKEND_DROPPED
from alpha_terminal.research.bars_store import rows_or_copy
from alpha_terminal.research.correlations import (
    FALLING_DAY,
    KIND,
    NAME,
    NO_SPY,
    STOCKS,
    chosen_files,
    count_of,
    figures,
    file_hint,
    kind_lines,
    not_read,
    prices_key,
    read_markets,
    shared_faults,
    shown,
)
from alpha_terminal.research.pair import (
    EDGE,
    LAGS,
    PAST,
    WAIT,
    came_back,
    came_back_by_chance,
    common,
    leads,
    ranks,
)
from alpha_terminal.setup_lab.load import MyData, line_of, not_asked, written
from alpha_terminal.setup_lab.study import SetupLabResult, record
from alpha_terminal.text import cut, day, table

NEEDED = PAST + WAIT
# Rounding in the last digits of a price must not make extremes of a ratio that never moves.
DIGITS = 12
WORDS = (
    "This describes the past. It is not a trade; no cost is in it.",
    "Daily bars are UTC days with extended hours, prices without dividends, survivors only.",
)


def _stock_beside_coin(symbols: tuple[str, str]) -> bool:
    held = {row["symbol"]: row["asset_class"] for row in rows_or_copy()[0]}
    kinds = [held.get(symbol) or lookup(symbol) for symbol in symbols]
    return "crypto" in kinds and any(kind in WEEKEND_DROPPED for kind in kinds)


# --- the text -------------------------------------------------------------------------------------


def _ratio_line(data: Mapping, names: str) -> str:
    ratio = data["ratio"]
    now = f"{ratio:,.2f}" if ratio >= 1 else f"{ratio:.4g}"
    return (
        f"{names} is now {now}. On a scale from 0 to 100, where 100 is the highest of the last "
        f"{PAST} days, {names} stands at {data['rank'] * 100:.0f}."
    )


def _extreme_lines(own: Mapping, chance: Mapping) -> list[str]:
    where = f"among the highest or lowest {EDGE:.0%} of its last {PAST} days"
    lines = []
    if own["extremes"]:
        times = count_of(own["extremes"], "time")
        lines.append(
            f"The ratio was {where} {times} (counted at most once in 20 days). In "
            f"{own['back']:.0%} it was back at its middle value within {WAIT} days."
        )
        if chance["back"] is not None:
            lines[0] += (
                f" Copies with random directions: {chance['back']:.0%}, 95% of them between "
                f"{chance['low']:.0%} and {chance['high']:.0%}."
            )
            if chance["low"] <= own["back"] <= chance["high"]:
                lines.append("This cannot be told apart from chance.")
    elif not own["too_new"]:
        lines.append(f"The ratio was never {where}: no extreme.")
    if new := own["too_new"]:
        verb, they, them = ("is", "it does", "it") if new == 1 else ("are", "they do", "them")
        lines.append(
            f"{count_of(new, 'extreme')} {verb} too new: {they} not have {WAIT} days after "
            f"{them} yet."
        )
    return lines


def _lead_lines(found: Mapping, names: list[str], stock_beside_coin: bool) -> list[str]:
    ways = [f"{names[0]} before {names[1]}", f"{names[1]} before {names[0]}"]
    rows = [
        [way, *map(shown, found[side].values())]
        for way, side in zip(ways, ("first_leads", "second_leads"), strict=True)
    ]
    lines = [
        "Who leads? Correlation of each close with later moves of the other market:",
        table([["", *(count_of(lag, "day") for lag in LAGS)], *rows]),
    ]
    if found["strongest"]:
        way = ways[found["strongest"] == "second"]
        share = round(found["rare"] * 100)
        lines.append(
            f"The strongest of these {2 * len(LAGS)} links is {way} by "
            f"{count_of(found['lag'], 'day')} ({shown(found['link'])}). "
            f"{share or 'Fewer than 1'} in 100 random shifts in time show one at least as strong."
        )
    lines.append(
        "Only moves that began after the first close was known are counted. Set close beside "
        "close, and a market that closes later can seem to lead."
    )
    if stock_beside_coin:
        lines.append(
            "The coin trades to the end of the UTC day; the stock's last trade can come hours "
            "earlier."
        )
    return lines


def _text(data: Mapping) -> str:
    names = [cut(symbol, NAME) for symbol in data["symbols"]]
    kinds = kind_lines(data)
    lines = [
        f"{names[0]} and {names[1]}: {data['bar_count']:,} common days, {day(data['bars_from'])} "
        f"to {day(data['bars_to'])}.",
        _ratio_line(data, " / ".join(names)),
        *_extreme_lines(data["came_back"], data["by_chance"]),
        *_lead_lines(data["leads"], names, data["stock_beside_coin"]),
        f"Correlation over all common days: {shown(data['means']['all'])}.",
        *(kinds + [FALLING_DAY] if kinds else []),
        *data["said"],
        *WORDS,
        *data["notes"],
    ]
    if data["run_id"]:
        said = f"Recorded as run {data['run_id']}; no rule is tested, so it is not a try."
        lines.append(data["repeat"].before(said))
    return "\n".join(lines)


def _sentence(text: str) -> SetupLabResult:
    return SetupLabResult(text=text, data={})


def two_markets(first: str, second: str, *, my_data: MyData = False) -> SetupLabResult:
    """The ratio of two markets, whether its extremes came back, and whether one of them leads.

    `my_data` is that of `correlations`: True for both, or a list with the names of the files.

    `from alpha_terminal.research.two_markets import two_markets; print(two_markets("GLD", "SLV"))`
    """
    if first == second:
        return _sentence(f"Name two different markets; here both are {cut(first, NAME)}.")
    asked = [first, second]
    if stray := not_asked(my_data, [*asked, STOCKS]):
        return _sentence(stray)
    files = chosen_files(asked, my_data)
    call = f"two_markets({written(first)}, {written(second)}"
    frames, unread, said = read_markets(asked, files)
    if unread:
        why = f"{not_read(unread)} {file_hint(call, asked, unread, files)}".rstrip()
        return _sentence(f"Two markets are needed. {why}")
    one, other = common(frames[first], frames[second])
    if len(one) < NEEDED:
        few = (
            f"{cut(first, NAME)} and {cut(second, NAME)} have {len(one)} days in common; {NEEDED} "
            f"are needed: {PAST} before an extreme and {WAIT} after it. {line_of(frames, files)}"
        )
        return _sentence(few.rstrip())
    if STOCKS not in frames:
        found, unread, _ = read_markets([STOCKS], files)
        frames |= found
    spy = frames[STOCKS]["close"] if STOCKS in frames else None
    if spy is None:
        said.append(NO_SPY)
    source = line_of(frames, files)
    contracts = contracts_note(symbol for symbol in asked if symbol not in files)
    said += filter(None, [source, file_hint(call, asked, unread, files), contracts])
    closes = {symbol: frames[symbol]["close"] for symbol in asked}
    faults = shared_faults(closes, asked, one.index)
    said += fault_lines(faults, len(asked))
    ratio = one["close"] / other["close"]
    level, seed_text = np.log(ratio).round(DIGITS), f"two-markets:{first}|{second}"
    data = figures(pd.DataFrame({first: one["close"], second: other["close"]}), spy) | {
        "ratio": float(ratio.iloc[-1]),
        "rank": float(ranks(level).iloc[-1]),
        "came_back": came_back(level),
        "by_chance": came_back_by_chance(level, seed_text),
        "leads": leads(one, other, seed_text),
        "stock_beside_coin": _stock_beside_coin((first, second)),
        "said": said,
        "bars_note": source,
        "faults": faults,
    }
    key = prices_key("two_markets", pd.concat({first: one, second: other}, axis=1))
    same = settings_key("two_markets", markets=asked, files=files)
    record(KIND, data, 0, {"symbols": data["symbols"]}, key, settings_key=same)
    return SetupLabResult(text=_text(data), data=data)
