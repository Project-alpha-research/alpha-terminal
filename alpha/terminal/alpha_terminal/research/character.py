"""Does a market trend or snap back? One market in full, or the whole bars library in one table.

Why it is built this way: every figure of `nature` has a value for pure chance too, so each one is
shown beside random prices of the same size and length, and the sentence comes from the variance
ratios alone, a rule that was fixed before any result was seen. In the table many markets are read
at once, so some look special by luck; the corrected value (Benjamini and Hochberg) counts all of
them. No rule is tested and nothing is bought, so neither call adds a try to a market.

Ask the assistant: "Does gold trend or snap back?" or "Which markets trend the most?"
"""

from __future__ import annotations

import hashlib

import httpx
import numpy as np
import pandas as pd

from alpha_terminal.engine.clean import UNKNOWN_CLASS, contract_note, contracts_note
from alpha_terminal.engine.data_flags import data_flags, fault_lines, panel_faults
from alpha_terminal.engine.recorded import SURVIVORS
from alpha_terminal.engine.repeats import settings_key
from alpha_terminal.reports.words import NOT_DEFINED
from alpha_terminal.research.bars_store import BarsStoreError, index, load_panel, stored_bars
from alpha_terminal.research.nature import (
    MIN_BARS,
    STEPS,
    figures,
    half_life,
    memory,
    sentence,
    variance_ratios,
)
from alpha_terminal.setup_lab.load import (
    SetupLabError,
    call_text,
    from_file,
    line_of,
    load_bars,
    with_hint,
)
from alpha_terminal.setup_lab.study import SetupLabResult, look_key, record
from alpha_terminal.terminal_api import TerminalApiError
from alpha_terminal.text import cut, day, table
from alpha_validation.proportion import benjamini_hochberg

KIND = "market_study"
NEEDED = MIN_BARS + 1  # bars, for `MIN_BARS` moves
TABLE_DRAWS = 2000
SHOWN = 10  # of each end of the table
LUCK = 0.05
STILL = 1e-12  # below this a price did not move; it is only rounding
NAME = 16  # characters of a symbol in a table; `data` holds the whole
_WORDS = (
    "This describes the days it was given. It is not a signal, and no cost is in it.",
    f"{SURVIVORS} A stock's day holds its extended hours, and prices are without dividends.",
)
_HALF_LIFE = (
    "A half-life is printed for random prices too. Read it only when the pull lies outside the "
    "random range."
)


def character(symbol: str, *, my_data: bool = False) -> SetupLabResult:
    """What one market's daily moves say about trending or snapping back, beside random prices.

    With `my_data=True` the bars are those of the owner's file of that name in My Data.
    """
    try:
        own_file = from_file(symbol, my_data)
        held = not own_file and any(row["symbol"] == symbol for row in index())
        bars = stored_bars(symbol) if held else load_bars(symbol, my_data=my_data, call="")
    except (BarsStoreError, SetupLabError, TerminalApiError, httpx.HTTPError, OSError) as error:
        call = call_text(character, symbol, my_data=True)
        return _one_sentence(with_hint(error, symbol, my_data, call))
    source = line_of([symbol], my_data)
    if len(bars) < NEEDED:
        few = f"{symbol} has {len(bars)} daily bars; this needs {NEEDED}. {source}"
        return _one_sentence(few.rstrip())
    moves = _moves(bars)
    if moves.std() < STILL:
        return _one_sentence(
            f"{symbol} did not move on any of its {len(bars):,} daily bars, so there is nothing "
            f"to read. {source}".rstrip()
        )
    split = len(moves) * 2 // 3
    data = _facts(symbol, bars["ts"]) | {
        "found": figures(moves, f"character:{symbol}"),
        "earlier": _ratios(moves[:split]),
        "recent": _ratios(moves[split:]),
        "split_day": day(bars["ts"].iloc[split + 1]),
        "bars_note": source,
    }
    data["notes"] += data_flags(bars, ())[1]
    if source:
        data["notes"].append(source)
    if UNKNOWN_CLASS in bars.attrs.get("note", ""):
        data["notes"].append(UNKNOWN_CLASS)
    if contracts := contract_note(symbol, bars):
        data["notes"].append(contracts)
    key, same = look_key(bars, ["character", symbol]), settings_key("character", market=symbol)
    record(KIND, data, 0, {"study": "character"}, key, settings_key=same)
    return SetupLabResult(text=_text(data), data=data)


def character_table(asset_class: str | None = None) -> SetupLabResult:
    """Every market of the bars library, from the strongest sign of a trend to the strongest sign
    of snapping back; `asset_class` keeps one group."""
    try:
        panel = load_panel(asset_class=asset_class, min_days=NEEDED)
    except BarsStoreError as error:
        return _one_sentence(str(error))
    seconds = panel.close.index.as_unit("s").asi8
    markets, keys, still = [], [], 0
    for symbol, column in panel.close.items():
        own = pd.DataFrame({"ts": seconds, "close": column.to_numpy()}).dropna()
        moves = _moves(own)
        if moves.std() < STILL:
            still += 1
            continue
        found = memory(moves, f"character:{symbol}", draws=TABLE_DRAWS)
        del found["copies"]  # 2,000 copies of a market take about 40 MB
        markets.append({"symbol": symbol, **found})
        keys.append(look_key(own, [symbol]))
    if not markets:
        group = f"no {asset_class} market" if asset_class else "no market"
        return _one_sentence(
            f"The bars library holds {group} with {NEEDED} daily bars that moved: run "
            "alpha-terminal scan to fill it, then ask again."
        )
    corrected = benjamini_hochberg([market["rare"] for market in markets]).qvalues
    for market, value in zip(markets, corrected, strict=True):
        market["corrected"] = float(value)
    markets.sort(key=lambda market: (-market["strength"], market["symbol"]))
    data = _facts(f"LIBRARY:{asset_class or 'all'}", pd.Series(seconds)) | {
        "markets": markets,
        "faults": panel_faults(panel.close[[market["symbol"] for market in markets]]),
        "short": len(panel.short),
        "still": still,
        "unreadable": len(panel.missing),
    }
    key = hashlib.sha256("|".join([data["symbol"], *keys]).encode()).hexdigest()
    same = settings_key("character_table", asset_class=asset_class)
    record(KIND, data, 0, {"study": "character_table"}, key, settings_key=same)
    return SetupLabResult(text=_table_text(data), data=data)


def _one_sentence(text: str) -> SetupLabResult:
    return SetupLabResult(text=text, data={})


def _moves(bars: pd.DataFrame) -> np.ndarray:
    return np.diff(np.log(bars["close"].to_numpy(dtype=float)))


def _ratios(moves: np.ndarray) -> dict[int, float | None]:
    if moves.std() < STILL:  # a market that traded in one part of its days only
        return dict.fromkeys(STEPS)
    return dict(zip(STEPS, map(float, variance_ratios(moves)[0]), strict=True))


def _facts(symbol: str, ts: pd.Series) -> dict:
    """What `study.record` reads of the bars."""
    return {
        "symbol": symbol,
        "bars_from": int(ts.iloc[0]),
        "bars_to": int(ts.iloc[-1]),
        "bar_count": len(ts),
        "commission_pct": 0.0,
        "commission_from": "not used",
        "warmup": 0,
        "seed": 0,
        "notes": [],
    }


def _text(data: dict) -> str:
    found, step = data["found"], data["found"]["step"]
    earlier, recent = (
        NOT_DEFINED if data[part][step] is None else f"{data[part][step]:.2f}"
        for part in ("earlier", "recent")
    )
    lines = [
        f"{data['symbol']}: {data['bar_count']:,} daily bars, {day(data['bars_from'])} to "
        f"{day(data['bars_to'])}. {sentence(found)}",
        "The sentence comes from the variance ratios alone; the other figures stand beside it.",
        table(
            [
                ["figure", "this market", "95% of random prices", "plain meaning"],
                *_figure_rows(found),
            ]
        ),
        _HALF_LIFE,
        f"Variance ratio over {step} bars: {earlier} in the earlier two thirds of the days, "
        f"{recent} since {data['split_day']}. The character of a market can change.",
        *data["notes"],
        *_WORDS,
        _counted(data),
    ]
    return "\n".join(line for line in lines if line)


def _figure_rows(found: dict) -> list[list[str]]:
    def row(name: str, figure: dict, meaning: str, digits: int = 2) -> list[str]:
        value, low, high = (f"{figure[key]:.{digits}f}" for key in ("value", "low", "high"))
        return [name, value, f"{low} to {high}", meaning]

    ratio = "above 1 moves carry on, below 1 they turn"
    slope = found["pull"]
    return [
        *(row(f"Variance ratio, {s} bars", found["ratios"][s], ratio) for s in STEPS),
        row(
            "Hurst", found["hurst"], "above 0.5 carries on, below 0.5 turns; compare with the range"
        ),
        row("One day with the next", found["lag_one"], "above 0 a day carries on the day before"),
        row("Volatility clustering", found["clustering"], "do wild days come together?"),
        row("Pull to its mean", slope, "below 0 the price is pulled back", digits=4),
        [
            "Half-life, bars",
            _bars(found["half_life"]),
            f"{_bars(half_life(slope['low']))} to {_bars(half_life(slope['high']))}",
            "until half of a distance from the mean is gone",
        ],
    ]


def _bars(count: float | None) -> str:
    return "no pull" if count is None else f"{count:,.0f}"


def _table_text(data: dict) -> str:
    markets, group = data["markets"], data["symbol"].partition(":")[2]
    count, under = len(markets), sum(market["corrected"] < LUCK for market in markets)
    head = ["market", "step", "ratio", "rare", "corrected"]
    rows = [
        [
            cut(market["symbol"], NAME),
            f"{market['step']} bars",
            f"{market['ratios'][market['step']]['value']:.2f}",
            f"{market['rare']:.4f}",
            f"{market['corrected']:.3f}",
        ]
        for market in markets
    ]
    printed = markets
    if count > 2 * SHOWN:
        printed = [*markets[:SHOWN], *markets[-SHOWN:]]
        shown = [
            f"The {SHOWN} strongest signs that moves carry on:",
            table([head, *rows[:SHOWN]]),
            f"The {SHOWN} strongest signs that moves turn, the strongest last:",
            table([head, *rows[-SHOWN:]]),
        ]
    else:
        shown = [table([head, *rows])]
    lines = [
        f"Which markets trend or snap back? {group.capitalize()} markets of the bars "
        f"library, {day(data['bars_from'])} to {day(data['bars_to'])}, each on its own days.",
        *shown,
        "Step = the one of 5, 20 and 60 bars with the strongest sign. Ratio above 1: moves carried "
        "on; below 1: they turned. Rare = the share of random price series with a sign at least as "
        "strong. The order is by the distance from 1 in units of the random spread.",
        f"{_count(count)} {'was' if count == 1 else 'were'} looked at. "
        f"About {round(count * LUCK)} of them would have a rare value of {LUCK:.2f} or less by "
        f"luck alone. The corrected value counts all of them. Values under {LUCK:.2f} after "
        f"correction: {under}.",
        "Picking a market from this list and testing a trend rule on the same days finds the same "
        "luck twice.",
        _left_out(data),
        *fault_lines(data["faults"], count),
        contracts_note(market["symbol"] for market in printed),
        *data["notes"],
        *_WORDS,
        _counted(data),
    ]
    return "\n".join(line for line in lines if line)


def _count(number: int) -> str:
    return f"{number:,} {'market' if number == 1 else 'markets'}"


def _left_out(data: dict) -> str:
    said = [
        f"{_count(data['short'])} with fewer than {NEEDED} bars" if data["short"] else "",
        f"{data['still']} that did not move" if data["still"] else "",
        f"{data['unreadable']} without a bars file" if data["unreadable"] else "",
    ]
    shown = ", ".join(part for part in said if part)
    return f"Left out: {shown}." if shown else ""


def _counted(data: dict) -> str:
    if not data["run_id"]:
        return ""  # the notes say that it is not recorded
    said = f"Recorded as run {data['run_id']}; it adds no try, because no rule was tested."
    return data["repeat"].before(said)
