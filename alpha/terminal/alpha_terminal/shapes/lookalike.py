"""`lookalike(symbol)`: the earlier stretches shaped like the last bars, and what followed them.

Why it is built this way: any stretch has a closest earlier one, also in a random series, so the
closest alone says nothing. What followed is therefore worked out as Setup Lab does for a setup:
entry at the next bar's open, after costs, beside random stretches of the same market with the same
spacing, with a range for the difference. `alike` says which stretches count, and why not the best.

No look-ahead: every stretch ends before the last `window` bars start and is chosen without the bars
after it; what followed, though measured on those bars, lies inside the bars the call was given.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_terminal.engine.costs import cost_pct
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
from alpha_terminal.setup_lab.report import row_lines
from alpha_terminal.setup_lab.study import horizon_figures
from alpha_terminal.shapes.alike import closest, likeness
from alpha_terminal.text import Reading, day

HORIZONS = (5, 10, 20)
SHOWN = 20
MIN_WINDOW = 5
TOP = 20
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
) -> Reading:
    """The closest earlier stretches of `symbol`, and the next 5, 10 and 20 bars after each.

    `top` is how many at most; without it, 20 or a quarter of the separate stretches there are. `df`
    replaces the market's own bars (the columns of `market_bars`); `as_of` asks an earlier day.
    """
    window, seed = whole(window, "window", MIN_WINDOW), whole(seed, "seed", 0)
    top = None if top is None else whole(top, "top", 1)
    bars = whole_bars(
        bars_until(market_bars(symbol) if df is None else df, as_of), symbol, ("open", "close")
    )
    with call("lookalike") as state:
        cost, source = cost_pct({"commission_pct": commission_pct})
    data = {
        "symbol": symbol,
        **bars_facts(bars),
        "window": window,
        "bars_note": bars.attrs.get("note", ""),
        "commission_pct": cost,
        "commission_from": source,
        "seed": seed,
        **_search(bars, symbol, window, top),
    }
    data["horizons"] = _after(bars, data)
    _add_days(bars, data)
    data["notes"] = [*state.notes, *horizon_facts(data)]
    options = {"window": window, "top": data["asked"], "commission_pct": cost, "seed": seed}
    data["recorded"] = record(
        "lookalike",
        symbol,
        bars_facts(bars),
        options,
        look_key(bars, options | {"symbol": symbol, "kind": "lookalike"}),
        variants=len(HORIZONS),
        costs={"on": cost > 0, "pct": cost, "from": source},
        labels=[] if cost > 0 else ["costs-off"],
    )
    return Reading(_render(data), data)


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
    fit = (len(alike) - 1) // apart + 1
    asked = top or max(1, min(TOP, fit // SHARE))
    chosen, level = closest(alike, asked, apart)

    def stretch(at: int) -> dict:
        return {"start": at, "end": at + window - 1, "likeness": float(alike[at])}

    return {
        "searched": len(alike),
        "fit": fit,
        "asked": asked,
        "level": level,
        "matches": [stretch(at) for at in chosen],
        "closest": stretch(int(np.nanargmax(alike))) if chosen else None,
    }


def _after(bars: pd.DataFrame, data: dict) -> dict:
    """Each horizon's figures. Random stretches end before the last bars start, as matches do."""
    ends = [m["end"] for m in data["matches"]]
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
        for match in data["matches"]:
            match.setdefault("after", {})[h] = known.get(match["end"])
    return rows


def _add_days(bars: pd.DataFrame, data: dict) -> None:
    ts = bars["ts"]
    data["query_from"] = int(ts.iloc[-data["window"]])
    for match in [*data["matches"], *([data["closest"]] if data["closest"] else [])]:
        match["from"], match["to"] = int(ts.iloc[match["start"]]), int(ts.iloc[match["end"]])


def _render(data: dict) -> str:
    matches = data["matches"]
    lines = [
        f"Lookalike: {data['symbol']}, its last {data['window']} daily bars "
        f"({day(data['query_from'])} to {day(data['bars_to'])}) beside {data['searched']} earlier "
        f"stretches since {day(data['bars_from'])}. UTC days; stock lists hold survivors only.",
    ]
    if data["bars_note"]:
        lines.append(data["bars_note"])
    lines += _which(data)
    for m in matches[-SHOWN:]:
        after = " ".join(pct(m["after"][h], 1) for h in HORIZONS)
        lines.append(f"{day(m['from'])} to {day(m['to'])} {m['likeness']:.2f} {after}")
    if len(matches) > SHOWN:
        lines.append(f"{len(matches) - SHOWN} older ones are in .data['matches'] and counted here.")
    for horizon, row in data["horizons"].items():
        lines += row_lines(horizon, row)
    lines += data["notes"]
    lines.append(
        "Every search finds a closest stretch, also in random prices; read the difference from "
        "random, not the likeness."
    )
    lines.append(
        f"{data['recorded']} Random: same market, same count, more than {CLUSTER_GAP_BARS} bars "
        f"apart, {RANDOM_DRAWS} draws, seed {data['seed']}."
    )
    return "\n".join(lines)


def _which(data: dict) -> list[str]:
    """How the stretches were chosen, how alike they are, and what the figures beside them mean."""
    cost, matches, best = data["commission_pct"], data["matches"], data["closest"]
    if not matches:
        return ["No earlier stretch moved the same way at all, so nothing can be said to follow."]
    source = "default" if data["commission_from"] == "default" else "as sent"
    lines = [
        f"Closest: {day(best['from'])} to {day(best['to'])}, likeness {best['likeness']:.2f} (1.00 "
        "is the same shape, below 0 the opposite way).",
        f"Counted: {len(matches)} of about {data['fit']} separate stretches, each on the first day "
        f"its likeness reached {data['level']:.2f}, so no later bar helped to choose it.",
    ]
    if len(matches) < data["asked"]:
        lines.append(f"{data['asked']} were asked; no other separate stretch fits that rule.")
    lines.append(
        f"Return after {'/'.join(str(h) for h in HORIZONS)} bars from the next open, after costs "
        f"of {cost:.2f}% a side ({source})" + (":" if cost > 0 else ", so not after costs:")
    )
    return lines
