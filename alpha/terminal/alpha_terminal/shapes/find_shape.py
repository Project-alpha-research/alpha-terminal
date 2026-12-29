"""`find_shape(symbol, start, end)`: where a stretch of one chart happened in the whole library.

Why it is built this way: the owner sees a shape and asks what came after it, and memory keeps the
good ones. So the search looks at every market, takes one level of likeness for all of them, and
shows the finds that lost beside those that gained. `alike.py` says why a find counts on the first
day that reaches the level and never on the best day of its group. A stretch on the same days in
another market is the same event and not more evidence, so it is counted apart.

No look-ahead: a find is chosen without the bars after it. What was known on the last day of the
asked stretch stands by itself: only finds and dates whose outcome was over by then.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from alpha_terminal.engine.clean import contract_note
from alpha_terminal.engine.costs import cost_pct
from alpha_terminal.engine.data_flags import by_kind, data_flags, fault_lines, largest_faults
from alpha_terminal.engine.state import call
from alpha_terminal.research.bars_store import BarsStoreError, stored_bars
from alpha_terminal.research.one_market import market_bars, whole_bars
from alpha_terminal.research.reading import (
    ResearchError,
    bars_facts,
    look_key,
    record,
    whole,
)
from alpha_terminal.setup_lab.blocks import block_days, mean_range
from alpha_terminal.setup_lab.controls import FEW_MATCHES, eligible_returns
from alpha_terminal.setup_lab.load import SetupLabError
from alpha_terminal.setup_lab.many import markets_of
from alpha_terminal.setup_lab.scan import EMPTY
from alpha_terminal.setup_lab.study import match_spans
from alpha_terminal.shapes.alike import first_days, likeness_to, shared_level
from alpha_terminal.shapes.find_report import render, write_page
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError
from alpha_terminal.text import Reading, day

KIND = "find_shape"
SHORTEST, LONGEST = 10, 120
FLOOR = 0.5  # a lower likeness is no find, however few there are
SAME_EVENT = 0.9
MOST_HORIZONS = 4
Read = Callable[[str], pd.DataFrame]


@dataclass(frozen=True)
class Stretch:
    symbol: str
    bars: pd.DataFrame  # the whole history of the market
    first: int
    last: int
    said: tuple[str, ...] = ()  # bars that were left out, and days that had none

    @property
    def close(self) -> np.ndarray:
        return self.bars["close"].to_numpy(dtype=float)[self.first : self.last + 1]

    @property
    def days(self) -> tuple[int, int]:
        ts = self.bars["ts"]
        return int(ts.iloc[self.first]), int(ts.iloc[self.last])


@dataclass
class Found:
    finds: list[dict] = field(default_factory=list)  # by their last day, the oldest first
    level: float | None = None
    markets: int = 0
    searched: int = 0  # stretches that were compared
    same_days: int = 0  # other markets with the same shape on the same days
    left_out: dict[str, str] = field(default_factory=dict)


def find_shape(
    symbol: str,
    start: str,
    end: str,
    *,
    group: str = "all",
    top: int = 30,
    horizons: Sequence[int] = (5, 20),
    commission_pct: float | None = None,
    as_page: bool = False,
    api: TerminalApi | None = None,
) -> Reading:
    """Where the bars of `symbol` from `start` to `end` happened in `group`, and what followed.

    `group` is that of `setup_many`. `top` is how many finds at most, over all markets together.
    `horizons` are days after the next open. `as_page` also draws the finds on a Notebook page.

    Example prompt: "Where did the shape of SPY from 1 April to 10 May 2024 happen before, and what
    came after?"
    """
    top, horizons = whole(top, "top", 1), _checked_horizons(horizons)
    symbol = str(symbol).strip().upper()
    stretch = take_stretch(_own_bars(symbol), symbol, start, end)
    name, held = markets_of(group)
    if not held:
        return Reading(EMPTY, {"markets": 0, "finds": []})
    with call(KIND) as state:
        cost, source = cost_pct({"commission_pct": commission_pct})
    symbols = [row["symbol"] for row in held]
    if name == "all" and symbol not in symbols:
        symbols.append(symbol)  # its own past counts too when the library does not hold it

    def read(market: str) -> pd.DataFrame:
        if market == symbol:
            return stretch.bars
        return whole_bars(stored_bars(market), market)

    found = search(stretch, symbols, read, top)
    rows = follow(found.finds, stretch, read, horizons, 2 * cost / 100)
    faults = _faults_of_others(found.finds, symbol, read, horizons)
    # Without its own past among the markets, only the stretch itself is used.
    used = (
        stretch.bars if symbol in symbols else stretch.bars.iloc[stretch.first : stretch.last + 1]
    )
    settings = {
        "from": day(stretch.days[0]),
        "to": day(stretch.days[1]),
        "group": name,
        "top": top,
        "horizons": list(horizons),
        "commission_pct": cost,
    }
    data = {
        "symbol": symbol,
        **settings,
        **vars(found),
        "count": len(stretch.close),
        "move": _move(stretch.close),
        "said": list(stretch.said),
        "rows": rows,
        "commission_from": source,
        "last_day": max(str(row["last"]) for row in held),
        "faults": by_kind(faults),
        "notes": [
            *state.notes,
            *data_flags(used, ())[1],
            *fault_lines(by_kind(faults), len(faults), held="find"),
            *_joined(stretch, found.finds),
        ],
        "page": "",
    }
    _record(data, stretch, settings)
    if as_page:
        data["page"] = write_page(api, data, stretch, read)
    return Reading(render(data), data)


def _faults_of_others(
    finds: list[dict], asked: str, read: Read, horizons: Sequence[int]
) -> dict[str, dict]:
    """The faults of each market with a find; the one that was asked for has its own sentences."""
    faults = {}
    for symbol in dict.fromkeys(find["symbol"] for find in finds if find["symbol"] != asked):
        bars, ends = read(symbol), [find["end"] for find in finds if find["symbol"] == symbol]
        spans = match_spans(bars["ts"].to_numpy(dtype=np.int64), ends, horizons)
        faults[symbol] = largest_faults(bars, spans)
    return faults


def _joined(stretch: Stretch, finds: list[dict]) -> list[str]:
    """The sentence on joined contracts, once, when a future is asked for or found."""
    said = [contract_note(stretch.symbol, stretch.bars)]
    said += [contract_note(find["symbol"], None) for find in finds]
    return list(dict.fromkeys(note for note in said if note))


def _record(data: dict, stretch: Stretch, settings: dict) -> None:
    """One ledger row; each horizon is a try, because the owner can choose between them."""
    asked = stretch.bars.iloc[stretch.first : stretch.last + 1]
    cost = data["commission_pct"]
    data["look_key"] = look_key(asked, {**settings, "symbol": stretch.symbol, "kind": KIND})
    data["recorded"] = record(
        KIND,
        stretch.symbol,
        bars_facts(asked),
        settings,
        data["look_key"],
        variants=len(data["horizons"]),
        costs={"on": cost > 0, "pct": cost, "from": data["commission_from"]},
        labels=[] if cost > 0 else ["costs-off"],
    )


# --- what is asked ---


def _checked_horizons(horizons: Sequence[int]) -> tuple[int, ...]:
    try:
        asked = tuple(dict.fromkeys(whole(h, "horizon", 1, 60) for h in horizons))
    except (TypeError, ResearchError):
        asked = ()
    if not 1 <= len(asked) <= MOST_HORIZONS:
        raise ResearchError(
            f"horizons must be 1 to {MOST_HORIZONS} whole numbers of days from 1 to 60, such as "
            f"(5, 20), not {horizons!r}."
        )
    return asked


def _own_bars(symbol: str) -> pd.DataFrame:
    try:
        return whole_bars(market_bars(symbol), symbol)
    except (TerminalApiError, SetupLabError) as error:
        raise ResearchError(f"No daily bars for {symbol}. {error}") from None


def _asked_day(text: str, name: str) -> int:
    try:
        return int(pd.Timestamp(text).timestamp())
    except (TypeError, ValueError):
        raise ResearchError(f"{name} must be a day such as 2024-04-01, not {text!r}.") from None


def take_stretch(bars: pd.DataFrame, symbol: str, start: str, end: str) -> Stretch:
    """The bars from `start` to `end`; a day without a bar gives way to the next one inside."""
    low, high = _asked_day(start, "start"), _asked_day(end, "end")
    if low > high:
        raise ResearchError(f"start must be before end, and {day(low)} is after {day(high)}.")
    ts = bars["ts"].to_numpy(dtype=np.int64)
    first, last = int(np.searchsorted(ts, low)), int(np.searchsorted(ts, high, side="right")) - 1
    count = max(0, last - first + 1)
    if not SHORTEST <= count <= LONGEST:
        raise ResearchError(
            f"{symbol} from {day(low)} to {day(high)} has {count} daily bars. Ask for {SHORTEST} "
            f"to {LONGEST}."
        )
    note = bars.attrs.get("note", "")
    said = [note] if note else []
    said += [
        f"{day(asked)} has no bar; the stretch {word} on {day(ts[at])}."
        for asked, word, at in ((low, "begins", first), (high, "ends", last))
        if ts[at] != asked
    ]
    stretch = Stretch(symbol, bars, first, last, tuple(said))
    if np.ptp(stretch.close) <= 1e-9 * stretch.close[-1]:
        raise ResearchError(
            f"The {count} closes of {symbol} from {day(low)} to {day(high)} are all the same, so "
            "they have no shape to look for."
        )
    return stretch


# --- the search ---


def _move(close: np.ndarray) -> float:
    return float(close[-1] / close[0] - 1)


def search(
    stretch: Stretch, symbols: Sequence[str], read: Read, top: int, level: float | None = None
) -> Found:
    """The finds in all markets at one level; `level` sets it by hand, else `top` does."""
    shape, count = stretch.close, len(stretch.close)
    began, ended = stretch.days
    found, kept = Found(), {}
    for symbol in symbols:
        try:
            bars = read(symbol)
        except (BarsStoreError, ResearchError) as error:
            found.left_out[symbol] = str(error)
            continue
        if len(bars) < count:
            found.left_out[symbol] = "too few bars"
            continue
        ts = bars["ts"].to_numpy(dtype=np.int64)
        alike = likeness_to(shape, bars["close"].to_numpy(dtype=float))
        first, last = ts[: len(alike)], ts[count - 1 :]
        shared = (last >= began) & (first <= ended)
        found.markets += 1
        found.searched += int((~shared).sum())
        # The stretch that ended on the same day or, without a bar on it, on the day before.
        at = int(np.searchsorted(last, ended, side="right")) - 1
        if symbol != stretch.symbol and at >= 0 and shared[at]:
            found.same_days += bool(alike[at] >= SAME_EVENT)
        kept[symbol] = np.where(shared, np.nan, alike)
    found.level = level
    if level is None and kept:
        found.level = shared_level(list(kept.values()), top, count, floor=FLOOR)
    if found.level is not None:
        for symbol, alike in kept.items():
            found.finds += _finds(symbol, alike, found.level, read, count)
    found.finds.sort(key=lambda find: (find["to"], find["symbol"]))
    return found


def _finds(symbol: str, alike: np.ndarray, level: float, read: Read, count: int) -> list[dict]:
    starts = first_days(alike, level, count)
    if not starts:
        return []
    bars = read(symbol)  # read again: the bars of all markets together would fill the memory
    ts, close = bars["ts"], bars["close"].to_numpy(dtype=float)
    return [
        {
            "symbol": symbol,
            "start": at,
            "end": at + count - 1,
            "from": int(ts.iloc[at]),
            "to": int(ts.iloc[at + count - 1]),
            "likeness": float(alike[at]),
            "move": _move(close[at : at + count]),
        }
        for at in starts
    ]


# --- what followed ---


def follow(
    finds: list[dict], stretch: Stretch, read: Read, horizons: Sequence[int], cost: float
) -> dict[int, dict]:
    """Each find's return after each horizon (written into it), and the figures of all of them.

    A return is set beside the mean of the dates of its own market: all of them, those that were
    over on the last day of the asked stretch, and those after it.
    """
    for find in finds:
        find["after"] = {}
    kept: dict[int, list[dict]] = {h: [] for h in horizons}
    for symbol in dict.fromkeys(find["symbol"] for find in finds):
        bars = read(symbol)
        own = [find for find in finds if find["symbol"] == symbol]
        for h in horizons:
            kept[h] += _outcomes(bars, own, h, cost, len(stretch.close) - 1, stretch.days[1])
    asked = f"{stretch.symbol}|{stretch.days}"
    return {h: _figures(kept[h], len(finds), h, f"find_shape|{asked}|{h}") for h in horizons}


def _outcomes(
    bars: pd.DataFrame, finds: list[dict], horizon: int, cost: float, warmup: int, asked_end: int
) -> list[dict]:
    """What followed the finds of one market, each with the usual return of its market's dates."""
    ts = bars["ts"].to_numpy(dtype=np.int64)
    at, plain = eligible_returns(bars["open"], bars["close"], warmup, horizon, 0.0)
    over = ts[np.minimum(at + horizon, len(ts) - 1)]
    parts = {"whole": over > 0, "known": over <= asked_end, "later": ts[at] > asked_end}
    usual = {
        name: float(plain[mask].mean() - cost) if mask.any() else None
        for name, mask in parts.items()
    }
    share = float((plain > 0).mean()) if len(plain) else 0.0
    rows = []
    for find in finds:
        k = find["end"] - warmup
        complete = 0 <= k < len(at)
        find["after"][horizon] = float(plain[k] - cost) if complete else None
        if complete:
            inside = {name: usual[name] for name, mask in parts.items() if mask[k]}
            rows.append(
                {
                    "ts": find["to"],
                    "return": float(plain[k] - cost),
                    "up": bool(plain[k] > 0),
                    "usual_up": share,
                    "usual": inside,
                }
            )
    return rows


def _figures(rows: list[dict], finds: int, horizon: int, seed_text: str) -> dict:
    def part(name: str) -> dict:
        inside = [row for row in rows if name in row["usual"]]
        if not inside:
            return {"n": 0, "difference": None, "range": None, "blocks": 0}
        apart = np.array([row["return"] - row["usual"][name] for row in inside])
        ts = np.array([row["ts"] for row in inside], dtype=np.int64)
        limits, blocks = mean_range(ts, apart, block_days(horizon), f"{seed_text}|{name}")
        return {
            "n": len(inside),
            "difference": float(apart.mean()),
            # From a few blocks the drawn range is far too narrow: chance alone would stand out.
            "range": limits if blocks >= FEW_MATCHES else None,
            "blocks": blocks,
        }

    return {
        "n": len(rows),
        "not_over": finds - len(rows),
        "mean": float(np.mean([row["return"] for row in rows])) if rows else None,
        "up": sum(row["up"] for row in rows),
        # Each market weighs as much as it has finds, as in the figure it stands beside.
        "usual_up": float(np.mean([row["usual_up"] for row in rows])) if rows else None,
        # Begun by the last day of the asked stretch, but not over by then.
        "open_then": sum(not {"known", "later"} & set(row["usual"]) for row in rows),
        **{name: part(name) for name in ("whole", "known", "later")},
    }
