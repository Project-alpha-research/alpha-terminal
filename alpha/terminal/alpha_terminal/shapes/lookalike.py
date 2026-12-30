"""`lookalike(symbol)`: the earlier stretches shaped like the last bars, and what followed them.

Why it is built this way: any stretch has a closest earlier one, also in a random series, so the
closest alone says nothing. What followed is therefore worked out as Setup Lab does for a setup:
entry at the next bar's open, after costs, beside random stretches of the same market with the same
spacing, with a range for the difference. `alike` says which stretches count, and why not the best.

There are two groups. The very alike stretches reached a fixed likeness, and stand first: that group
is empty when the shape never came back. The closest stretches are there in any history, but their
level goes down until there are enough of them. A shape that really came back is then counted some
days before it is complete, among stretches that are hardly alike, and its result is lost in theirs.
A caller who sends `top` has chosen, and gets the closest alone.

No look-ahead: every stretch ends before the last `window` bars start and is chosen without the bars
after it; what followed, though measured on those bars, lies inside the bars the call was given.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from alpha_terminal.engine.clean import contract_note
from alpha_terminal.engine.costs import cost_pct
from alpha_terminal.engine.data_flags import data_flags
from alpha_terminal.engine.repeats import settings_key
from alpha_terminal.engine.state import call
from alpha_terminal.research.one_market import bars_until, market_bars, whole_bars
from alpha_terminal.research.reading import (
    ResearchError,
    bars_facts,
    look_key,
    pct,
    record,
    whole,
)
from alpha_terminal.setup_lab.controls import (
    CLUSTER_GAP_BARS,
    RANDOM_DRAWS,
    eligible_returns,
)

# Setup Lab's own figures and words, so that one kind of number is worked out in one place.
from alpha_terminal.setup_lab.facts import horizon_facts
from alpha_terminal.setup_lab.load import call_text
from alpha_terminal.setup_lab.report import row_lines
from alpha_terminal.setup_lab.study import horizon_figures
from alpha_terminal.shapes.alike import closest, first_days, likeness
from alpha_terminal.text import Reading, day, fit

HORIZONS = (5, 10, 20)
SHOWN = 20
MIN_WINDOW = 5
TOP = 20
VERY_ALIKE = 0.95  # fixed, so it reads nothing of the history; most random walks hold none
SHARE = 4  # "the closest" are at most one in four of the separate stretches a history holds


def lookalike(
    symbol: str,
    window: int = 20,
    *,
    top: int | None = None,
    as_of: str | None = None,
    commission_pct: float | None = None,
    seed: int = 7,
    df: pd.DataFrame | None = None,
    my_data: bool = False,
) -> Reading:
    """The earlier stretches of `symbol` most like its last bars, and the next 5, 10 and 20 bars.

    Without `top`: the very alike ones, then the closest, which are at most 20 or a quarter of the
    separate stretches there are. `top` asks for the closest alone, and is how many at most. `df`
    replaces the market's own bars (the columns of `market_bars`), and `my_data=True` reads the
    owner's file of that name in My Data; `as_of` asks an earlier day.
    """
    if my_data and df is not None:
        raise ResearchError("df= brings its own bars and my_data= reads a file. Use one of them.")
    window, seed = whole(window, "window", MIN_WINDOW), whole(seed, "seed", 0)
    top = None if top is None else whole(top, "top", 1)
    if df is None:
        asked = {"window": window, "top": top, "as_of": as_of, "commission_pct": commission_pct}
        own_call = call_text(lookalike, symbol, **asked, seed=seed, my_data=True)
        df = market_bars(symbol, my_data=my_data, call=own_call)
    bars = whole_bars(bars_until(df, as_of), symbol, ("open", "close"))
    with call("lookalike") as state:
        cost, source = cost_pct({"commission_pct": commission_pct})
    data = {
        "symbol": symbol,
        **bars_facts(bars),
        "window": window,
        "bars_note": bars.attrs.get("note", ""),
        "bars_faults": data_flags(bars, ())[1],
        "commission_pct": cost,
        "commission_from": source,
        "seed": seed,
        **_search(bars, symbol, window, top),
    }
    data["horizons"] = _after(bars, data, data["matches"])
    if data["very_alike"]:
        data["very_alike"]["horizons"] = _after(bars, data, data["very_alike"]["matches"])
    _add_days(bars, data)
    contracts = contract_note(symbol, bars)
    said = [*state.notes, *([contracts] if contracts else [])]
    data["notes"] = [*said, *horizon_facts(data)]
    options = {"window": window, "top": data["asked"], "commission_pct": cost, "seed": seed}
    groups = _printed(data)
    if len(groups) > 1:  # another look than the closest alone, so it gets another key
        options["very_alike"] = VERY_ALIKE
    known = {}
    if as_of is not None:  # without a day it asks about today: another question on another day
        known["settings_key"] = settings_key("lookalike", market=symbol, as_of=as_of, **options)
    data["recorded"] = record(
        "lookalike",
        symbol,
        bars_facts(bars),
        options,
        look_key(bars, options | {"symbol": symbol, "kind": "lookalike"}),
        variants=len(HORIZONS) * len(groups),
        costs={"on": cost > 0, "pct": cost, "from": source},
        labels=[] if cost > 0 else ["costs-off"],
        bars_note=data["bars_note"],
        **known,
    )
    return Reading(_render(data, groups, said), data)


def _search(bars: pd.DataFrame, symbol: str, window: int, top: int | None) -> dict:
    """Which stretches count, by the bar each starts and ends on."""
    if len(bars) < 3 * window:
        raise ResearchError(
            f"A search with a window of {window} needs at least {3 * window} daily bars; "
            f"{symbol} has {len(bars)}."
        )
    close = bars["close"].to_numpy(float)
    if np.ptp(close[-window:]) <= 1e-9 * close[-1]:
        raise ResearchError(
            f"The last {window} closes of {symbol} are all the same, so they have no shape to look "
            "for."
        )
    alike = likeness(close, window)
    apart = max(window, CLUSTER_GAP_BARS + 1)  # the random stretches keep this spacing too
    room = (len(alike) - 1) // apart + 1
    asked = top or max(1, min(TOP, room // SHARE))
    chosen, level = closest(alike, asked, apart)

    def stretch(at: int) -> dict:
        return {"start": at, "end": at + window - 1, "likeness": float(alike[at])}

    def counted(at: int) -> dict:
        """`best` reads later bars, so it is for the reader's eye and no figure uses it."""
        return stretch(at) | {"best": stretch(at + int(np.nanargmax(alike[at : at + window])))}

    very = [counted(at) for at in first_days(alike, VERY_ALIKE, apart)]
    return {
        "searched": len(alike),
        "fit": room,
        "asked": asked,
        "level": level,
        "matches": [counted(at) for at in chosen],
        "closest": stretch(int(np.nanargmax(alike))) if chosen else None,
        "very_alike": {"level": VERY_ALIKE, "matches": very} if top is None else None,
    }


def _after(bars: pd.DataFrame, data: dict, matches: list[dict]) -> dict:
    """Each horizon's figures. Random stretches end before the last bars start, as matches do."""
    ends = [m["end"] for m in matches]
    ts = bars["ts"].to_numpy(dtype="int64")
    query, cost = len(bars) - data["window"], 2 * data["commission_pct"] / 100
    rows = {}
    for h in HORIZONS:
        usable = eligible_returns(
            bars["open"], bars["close"], data["window"] - 1, h, cost, stop=query
        )
        rows[h] = horizon_figures(ts, ends, usable, h, f"{data['symbol']}|{h}|{data['seed']}")
        positions, returns = usable
        known = dict(zip(positions.tolist(), returns.tolist(), strict=True))
        for match in matches:
            match.setdefault("after", {})[h] = known.get(match["end"])
    return rows


def _add_days(bars: pd.DataFrame, data: dict) -> None:
    ts = bars["ts"]
    data["query_from"] = int(ts.iloc[-data["window"]])
    matches = [*data["matches"], *(data["very_alike"] or {"matches": []})["matches"]]
    named = [data["closest"]] if data["closest"] else []
    for match in [*matches, *(m["best"] for m in matches), *named]:
        match["from"], match["to"] = int(ts.iloc[match["start"]]), int(ts.iloc[match["end"]])


def _printed(data: dict) -> dict[str, dict]:
    """The groups the text shows, each by its place in `.data`; the same stretches show once."""
    very, near = data["very_alike"], {"": data}
    if not very or not very["matches"]:
        return near
    first = {"['very_alike']": very}
    same = [m["start"] for m in very["matches"]] == [m["start"] for m in data["matches"]]
    return first if same or not data["matches"] else first | near


def _render(data: dict, groups: dict[str, dict], said: list[str]) -> str:
    """Every figure stays; when the text is too long, the oldest of the closest lines go first."""
    head = [
        f"Lookalike: {data['symbol']}, its last {data['window']} daily bars "
        f"({day(data['query_from'])} to {day(data['bars_to'])}) beside {data['searched']} earlier "
        f"stretches since {day(data['bars_from'])}. UTC days; stock lists hold survivors only.",
        *([data["bars_note"]] if data["bars_note"] else []),
        *data["bars_faults"],
    ]
    tail = [
        *said,
        "Every search finds a closest stretch, also in random prices; read the difference from "
        "random, not the likeness.",
        f"{data['recorded']} Random: same market, same count, more than {CLUSTER_GAP_BARS} bars "
        f"apart, {RANDOM_DRAWS} draws, seed {data['seed']}.",
    ]
    newest = [(at, m) for at, group in groups.items() for m in group["matches"][: -SHOWN - 1 : -1]]

    def draw(kept: Sequence[tuple[str, dict]]) -> list[str]:
        lines = []
        for at, group in groups.items():
            lines += _which(data) if group is data else _very(group)
            if at == next(iter(groups)) and group["matches"]:
                lines += _columns(data)
            shown = [m for place, m in kept if place == at]
            lines += [_line(m) for m in reversed(shown)]
            if older := len(group["matches"]) - len(shown):
                are = "one is" if older == 1 else "ones are"
                lines.append(f"{older} older {are} in .data{at}['matches'] and counted here.")
            for horizon, row in group["horizons"].items():
                lines += row_lines(horizon, row)
            lines += horizon_facts(data | {"horizons": group["horizons"]})
        return lines

    return fit(head, newest, tail, left_out=lambda _: "", draw=draw)


def _line(match: dict) -> str:
    after, best = " ".join(pct(match["after"][h], 1) for h in HORIZONS), match["best"]
    return (
        f"{day(match['from'])} to {day(match['to'])} {match['likeness']:.2f} {after}, "
        f"best {best['likeness']:.2f} on {day(best['to'])}"
    )


def _very(group: dict) -> list[str]:
    count = len(group["matches"])
    return [
        f"Very alike ({VERY_ALIKE:.2f} or more): {count} separate "
        f"stretch{'' if count == 1 else 'es'}, each on the first day its likeness (1.00 is the "
        "same shape) reached that fixed level."
    ]


def _which(data: dict) -> list[str]:
    """How the closest stretches were chosen, and how alike they are."""
    matches, best, very = data["matches"], data["closest"], data["very_alike"]
    if not matches:
        return ["No earlier stretch moved the same way at all, so nothing can be said to follow."]
    lines = []
    if very and not very["matches"]:
        lines.append(
            f"No earlier stretch was very alike ({VERY_ALIKE:.2f} or more). The ones below are "
            "only the closest there are."
        )
    if very:
        lines.append(f"The closest {len(matches)}, likeness {data['level']:.2f} or more:")
    lines += [
        f"Closest: {day(best['from'])} to {day(best['to'])}, likeness {best['likeness']:.2f} (1.00 "
        "is the same shape, below 0 the opposite way).",
        f"Counted: {len(matches)} of about {data['fit']} separate stretches, each on the first day "
        f"its likeness reached {data['level']:.2f}, so no later bar helped to choose it.",
    ]
    if len(matches) < data["asked"]:
        lines.append(f"{data['asked']} were asked; no other separate stretch fits that rule.")
    return lines


def _columns(data: dict) -> list[str]:
    """What the figures on each line mean; said once, above the first list."""
    cost = data["commission_pct"]
    source = "default" if data["commission_from"] == "default" else "as sent"
    return [
        "Best: the highest likeness of the stretches that start less than one window later. No "
        "figure uses it: the best day was known only later.",
        f"Return after {'/'.join(str(h) for h in HORIZONS)} bars from the next open, after costs "
        f"of {cost:.2f}% a side ({source})" + (":" if cost > 0 else ", so not after costs:"),
    ]
