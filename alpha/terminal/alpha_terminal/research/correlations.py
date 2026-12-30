"""Which markets move together, on calm days and in a falling market.

Example prompt: "Do gold, stocks and Bitcoin move together, also in a falling market?"

Why it is built this way: the figures come from `market_links`; this module reads the bars, writes
the sentences and records the look. No rule is tested and no trade is made, so the ledger row holds
no try and a later backtest on SPY counts the same tries. A market that cannot be read is named and
the others are shown. Files in My Data are read only when `my_data` asks for them, and SPY beside
the markets only when a list names it. With many markets only the pairs at the two ends are
printed, and `data` holds every pair.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from itertools import combinations

import numpy as np
import pandas as pd

from alpha_terminal.engine.clean import UNKNOWN_CLASS, contracts_note
from alpha_terminal.engine.data_flags import fault_lines, panel_faults
from alpha_terminal.engine.repeats import settings_key
from alpha_terminal.reports.words import NOT_DEFINED
from alpha_terminal.research.bars_store import BarsStoreError, rows_or_copy, stored_bars
from alpha_terminal.research.market_links import MIN_DAYS, common_returns, compare, middle, weather
from alpha_terminal.setup_lab.load import (
    MyData,
    SetupLabError,
    from_file,
    line_of,
    load_bars,
    not_asked,
    offer,
    written,
)
from alpha_terminal.setup_lab.study import SetupLabResult, record
from alpha_terminal.terminal_api import TerminalApiError
from alpha_terminal.text import cut, day, fit, table

KIND = "market_study"
STOCKS = "SPY"  # its closes say which days are falling ones
NO_SPY = "SPY cannot be read, so calm and falling days cannot be told apart."
MOST = 12
FULL_TABLE = 6  # with more markets the table would be too wide to read
ENDS = 5
MIN_RETURNS = 3  # two returns always give a correlation of 1 or -1
NAME, REASON = 16, 90  # characters in the text; `data` holds the whole
FALLING_DAY = (
    "A falling day is one on which SPY stood 10% or more under its high of 252 bars the evening "
    "before. It can be a day of recovery."
)
WORDS = (
    "A correlation says that two markets move on the same days. "
    "It does not say that one moves the other.",
    FALLING_DAY,
    "Stocks with their extended hours and coins are both read at the end of the UTC day. "
    "Dividends are left out; survivors only.",
)


def read_markets(
    symbols: Sequence[str], my_data: MyData = False
) -> tuple[dict[str, pd.DataFrame], dict[str, Exception], list[str]]:
    """The opens and closes by day, why a market has none, and what must be said of the bars."""
    # The copy too: a damaged index must not send every market to the terminal without need.
    held = {row["symbol"] for row in rows_or_copy()[0]}
    frames, unread, said = {}, {}, []
    for symbol in symbols:
        try:
            if symbol in held and not from_file(symbol, my_data):
                bars = stored_bars(symbol)
            else:
                bars = load_bars(symbol, my_data=my_data, call="")
        except (BarsStoreError, SetupLabError, TerminalApiError, OSError) as error:
            unread[symbol] = error
            continue
        if UNKNOWN_CLASS in bars.attrs.get("note", ""):
            said.append(f"{cut(symbol, NAME)}: {UNKNOWN_CLASS}")
        frames[symbol] = pd.DataFrame(
            {name: bars[name].to_numpy() for name in ("open", "close")},
            index=pd.to_datetime(bars["ts"], unit="s"),
        )
    return frames, unread, said


def read_closes(
    symbols: Sequence[str], my_data: MyData = False
) -> tuple[dict[str, pd.Series], dict[str, Exception], list[str]]:
    """`read_markets` for a caller that needs the closes alone."""
    frames, unread, said = read_markets(symbols, my_data)
    return {symbol: bars["close"] for symbol, bars in frames.items()}, unread, said


def shared_faults(
    closes: Mapping[str, pd.Series], symbols: Sequence[str], common: pd.DatetimeIndex
) -> dict[str, list[dict]]:
    """The jumps and gaps of each market over the common days, on its own bars: from Friday to
    Monday is no one-day move of a coin beside a stock."""
    own = pd.DataFrame({symbol: closes[symbol] for symbol in symbols})
    return panel_faults(own.loc[common[0] : common[-1]])


def chosen_files(asked: Sequence[str], my_data: MyData) -> list[str]:
    """The names to read from My Data. SPY beside the markets is one only when a list names it: a
    plain True is about the markets."""
    chosen = [symbol for symbol in asked if from_file(symbol, my_data)]
    if STOCKS not in asked and my_data is not True and from_file(STOCKS, my_data):
        chosen.append(STOCKS)
    return chosen


def file_hint(
    call: str, asked: Sequence[str], unread: Mapping[str, Exception], files: Sequence[str]
) -> str:
    """The whole call again with the names of all files it then reads; `call` is its text up to the
    markets. It stands after `not_read`, which cuts each reason."""

    def again(names: Sequence[str]) -> str:
        every = [s for s in dict.fromkeys([*asked, STOCKS]) if s in names or s in files]
        return f"{call}, my_data={True if every == list(asked) else written(every)})"

    return offer(unread, files, again)


def not_read(unread: Mapping[str, object]) -> str:
    """The markets without bars, each with its reason, as the end of a sentence."""
    why = "; ".join(f"{cut(s, NAME)} ({cut(e, REASON)})" for s, e in unread.items())
    return f"Not read: {why}."


def _separate(corr: np.ndarray | None) -> float | None:
    """How many markets without any link would spread as much: n equal ones give 1."""
    return None if corr is None else float(1 / (corr**2).mean())


def prices_key(name: str, prices: pd.DataFrame) -> str:
    """One identity per look: the same call on the same days and prices is the same look."""
    digest = hashlib.sha256(json.dumps([name, list(prices.columns)]).encode())
    digest.update(prices.index.as_unit("s").asi8.tobytes())
    digest.update(prices.to_numpy(dtype=np.float64).tobytes())
    return digest.hexdigest()


def figures(prices: pd.DataFrame, spy: pd.Series | None) -> dict:
    """What `record` and the text need, from the closes on the common days and SPY's closes."""
    returns = common_returns(dict(prices.items()))
    symbols, days = list(prices.columns), prices.index.as_unit("s").asi8
    if spy is None:
        fell = pd.Series(None, index=returns.index, dtype=object)
    else:
        fell = weather(spy, returns.index)
    found = compare(returns, fell, "+".join(symbols))
    every = returns.corr().to_numpy()
    kinds = {"all": every, "calm": found["calm"], "falling": found["falling"]}
    return {
        "symbol": "+".join(symbols),
        "symbols": symbols,
        "bars_from": int(days[0]),
        "bars_to": int(days[-1]),
        "bar_count": len(prices),
        "commission_pct": 0.0,
        "commission_from": "not used",
        "warmup": 0,
        "seed": 0,
        "notes": [],
        **found,
        **kinds,
        "fell": fell.tolist(),
        "means": {kind: None if c is None else middle(c) for kind, c in kinds.items()},
        "separate": {kind: _separate(c) for kind, c in kinds.items()},
        "pairs": [
            (
                symbols[a],
                symbols[b],
                *(None if c is None else float(c[a, b]) for c in kinds.values()),
            )
            for a, b in combinations(range(len(symbols)), 2)
        ],
    }


# --- the text -------------------------------------------------------------------------------------


def shown(value: float | None, form: str = "z.2f") -> str:
    # nan: a market whose price stood still has no correlation.
    return NOT_DEFINED if value is None or math.isnan(value) else format(value, form)


def _full_table(data: Mapping) -> list[str]:
    names = [cut(symbol, NAME) for symbol in data["symbols"]]
    if len(names) > FULL_TABLE:
        return []
    rows = [[name, *map(shown, row)] for name, row in zip(names, data["all"], strict=True)]
    return ["Correlation over all days:", table([["", *names], *rows])]


def _printed_pairs(data: Mapping) -> list[tuple]:
    """Every pair of a few markets; of many, those that move together most and least."""
    if len(data["symbols"]) <= FULL_TABLE:
        return data["pairs"]
    defined = [pair for pair in data["pairs"] if not math.isnan(pair[2])]
    ranked = sorted(defined, key=lambda pair: -pair[2])
    return ranked if len(ranked) <= 2 * ENDS else [*ranked[:ENDS], *ranked[-ENDS:]]


def _pair_table(data: Mapping, pairs: Sequence[tuple]) -> list[str]:
    if not pairs:
        return []
    few = len(data["symbols"]) <= FULL_TABLE
    first = 3 if few else 2  # the full table already shows the correlation over all days
    head = ["Pair", "calm days", "falling days"] if few else ["Pair", "all days", "calm", "falling"]
    rows = [
        [f"{cut(pair[0], NAME)} and {cut(pair[1], NAME)}", *map(shown, pair[first:])]
        for pair in pairs
    ]
    title = (
        "Correlation of each pair:"
        if few
        else f"Of {len(data['pairs'])} pairs, the {ENDS} that move together most and the "
        f"{ENDS} that do so least, by their correlation over all days:"
    )
    return [title, table([head, *rows])]


def count_of(number: int, word: str) -> str:
    return f"{number:,} {word}{'' if number == 1 else 's'}"


def _range_lines(data: Mapping) -> list[str]:
    counts = {"calm": data["calm_days"], "falling": data["falling_days"]}
    few = [
        f"Only {count_of(count, f'{kind} day')}: no range."
        for kind, count in counts.items()
        if count < MIN_DAYS
    ]
    if few:
        return few
    calm, falling = data["means"]["calm"], data["means"]["falling"]
    # nan: a market stood still on one kind of days.
    if data["range"] is None or not np.isfinite([calm, falling, *data["range"]]).all():
        return ["No range: too few of the redrawn histories have a correlation on both kinds."]
    low, high = data["range"]
    lines = [f"Difference {falling - calm:+z.2f}, 95% range {low:+z.2f} to {high:+z.2f}."]
    if low <= 0 <= high:
        lines.append("This change cannot be told apart from chance.")
    return lines


def kind_lines(data: Mapping) -> list[str]:
    """What changes in a falling market, for all pairs together."""
    known = data["calm_days"] + data["falling_days"]
    if not known:
        return []
    means, separate = data["means"], data["separate"]
    pairs = len(data["pairs"])
    over = "the one pair" if pairs == 1 else f"all {pairs} pairs"
    lines = [
        f"Mean over {over}: {shown(means['calm'])} on {count_of(data['calm_days'], 'calm day')}, "
        f"{shown(means['falling'])} on {count_of(data['falling_days'], 'falling day')}.",
        *_range_lines(data),
    ]
    if data["falling_days"]:
        come = "day comes" if data["falling_days"] == 1 else "days come"
        source = (
            f"The {data['falling_days']:,} falling {come} from "
            f"{count_of(data['falls'], 'separate fall')}."
        )
        if data["range"] is not None:
            source += (
                " With few falls this range is too narrow: links between markets also drift for "
                "other reasons."
            )
        lines.append(source)
    if before := len(data["fell"]) - known:
        lines.append(f"{count_of(before, 'day')} before SPY's first bar: of neither kind.")
    lines.append(
        f"These {len(data['symbols'])} markets behave like about {shown(separate['calm'], '.1f')} "
        f"separate ones on calm days and {shown(separate['falling'], '.1f')} on falling days."
    )
    return lines


def _text(data: Mapping) -> str:
    head = [
        f"{len(data['symbols'])} markets on {data['bar_count']:,} common days, "
        f"{day(data['bars_from'])} to {day(data['bars_to'])}. A return runs from one common day to "
        "the next, so a coin's weekend is in its next stock day.",
        *(f"Left out: {cut(s, NAME)}: {cut(why, REASON)}" for s, why in data["left_out"].items()),
        *data["said"],
        *_full_table(data),
    ]
    recorded = (
        [
            data["repeat"].before(
                f"Recorded as run {data['run_id']}; no rule is tested, so it is not a try."
            )
        ]
        if data["run_id"]
        else []
    )
    return fit(
        head,
        _printed_pairs(data),
        [*kind_lines(data), *WORDS, *data["notes"], *recorded],
        left_out=lambda count: f"Pairs not shown to keep this short: {count}." if count else "",
        draw=lambda pairs: _pair_table(data, pairs),
    )


def _sentence(text: str) -> SetupLabResult:
    return SetupLabResult(text=text, data={})


def correlations(symbols: Sequence[str], *, my_data: MyData = False) -> SetupLabResult:
    """How 2 to 12 markets move together: over all days, on calm days and in a falling market.

    `my_data=True` reads all of them from the owner's files in My Data, and a list only those it
    names. SPY, which tells calm from falling days, is a file only when a list names it.

    `from alpha_terminal.research.correlations import correlations;
    print(correlations(["SPY", "GLD", "BTC/USD"]))`
    """
    asked = list(dict.fromkeys([symbols] if isinstance(symbols, str) else symbols))
    if not 2 <= len(asked) <= MOST:
        return _sentence(
            f"Name 2 to {MOST} different markets to compare; here the number is {len(asked)}."
        )
    if stray := not_asked(my_data, [*asked, STOCKS]):
        return _sentence(stray)
    files, call = chosen_files(asked, my_data), f"correlations({written(asked)}"
    closes, unread, said = read_closes(asked, files)
    if len(closes) < 2:
        why = f"{not_read(unread)} {file_hint(call, asked, unread, files)}".rstrip()
        return _sentence(f"Fewer than two of these markets can be read. {why}")
    prices = pd.concat(closes, axis=1, join="inner").dropna()
    if len(prices) <= MIN_RETURNS:
        return _sentence(
            f"These markets have {len(prices)} days in common, too few to compare: "
            f"choose markets with bars over the same years. {line_of(closes, files)}".rstrip()
        )
    spy = closes.get(STOCKS)
    if spy is None and STOCKS not in unread:
        found, missing, _ = read_closes([STOCKS], files)
        spy, unread = found.get(STOCKS), unread | missing
        closes |= found
    data = figures(prices, spy)
    if spy is None:
        said.append(NO_SPY)
    source = line_of(closes, files)
    contracts = contracts_note(symbol for symbol in closes if symbol not in files)
    said += filter(None, [source, file_hint(call, asked, unread, files), contracts])
    left_out = {symbol: str(error) for symbol, error in unread.items()}
    faults = shared_faults(closes, data["symbols"], prices.index)
    said += fault_lines(faults, len(data["symbols"]))
    data |= {"left_out": left_out, "said": said, "bars_note": source, "faults": faults}
    same = settings_key("correlations", markets=data["symbols"], files=files)
    key = prices_key("correlations", prices)
    record(KIND, data, 0, {"symbols": data["symbols"]}, key, settings_key=same)
    return SetupLabResult(text=_text(data), data=data)
