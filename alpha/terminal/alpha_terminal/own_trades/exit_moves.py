"""What the owner sells: gains against losses, and his exits beside his own holding times.

Why it is built this way: each number is one a person can work out by hand. The two shares are
those of Odean 1998, "Are Investors Reluctant to Realize Their Losses?" (Journal of Finance 53):
on each day on which something was sold, every position held is a gain or a loss, taken or not.
The holding-time check keeps the owner's own entries and holding times and only deals the times out
again, so it asks one thing: did the exits come at better moments than their lengths alone give?
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from alpha_terminal.own_trades.read import OpenTrade, OwnTrade

DRAWS = 2000


def comparable[T: (OwnTrade, OpenTrade)](
    trades: Sequence[T], bars: Mapping[str, pd.DataFrame]
) -> tuple[list[T], int]:
    """The trades whose entry price lies in the range of its day, and how many do not.

    LSE's prices are adjusted for later splits and a person's own are not, so a trade before a
    split cannot be set beside the bars. The range is widened by 2% for another exchange's price.
    """
    kept = []
    for t in trades:
        table = bars.get(t.symbol)
        if table is None:
            continue
        day = table[table["ts"] // 86_400 == int(t.opened.timestamp()) // 86_400]
        if len(day) and day["low"].iloc[0] * 0.98 <= t.entry <= day["high"].iloc[0] * 1.02:
            kept.append(t)
    return kept, len(trades) - len(kept)


def shares_taken(
    trades: Sequence[OwnTrade],
    bars: Mapping[str, pd.DataFrame],
    still_open: Sequence[OpenTrade] = (),
) -> dict:
    """Odean's two shares: gains taken of all gains, losses taken of all losses, on selling days.

    `bars` holds daily bars by symbol, `ts` the start of the UTC day. A position held through a
    selling day is a paper gain when that day's low lies above its entry price, a paper loss when
    its high lies below it, and neither when the day's range holds the entry price (for a short,
    the mirror). `still_open` counts in the same way: a loss that was never sold is a loss held, and
    without it the second share would be too high. A sale of a part does not make a selling day;
    the day the position is closed does. A position without a bar on that day is left out and
    counted.
    """
    counts = dict.fromkeys(("gains_taken", "losses_taken", "gains_held", "losses_held"), 0)
    no_bar = 0
    ranges = {
        symbol: {int(r.ts) // 86_400: (r.low, r.high) for r in table.itertuples()}
        for symbol, table in bars.items()
    }
    held = [(t, t.closed.floor("D")) for t in trades] + [(t, None) for t in still_open]
    for day in sorted({t.closed.floor("D") for t in trades}):
        for t, closed in held:
            if closed == day:
                gross = t.side * (t.exit - t.entry)
                counts["gains_taken"] += gross > 0
                counts["losses_taken"] += gross < 0
            elif t.opened.floor("D") < day and (closed is None or day < closed):
                found = ranges.get(t.symbol, {}).get(int(day.timestamp()) // 86_400)
                if found is None:
                    no_bar += 1
                    continue
                worst, best = found if t.side > 0 else (-found[1], -found[0])
                entry = t.side * t.entry
                counts["gains_held"] += worst > entry
                counts["losses_held"] += best < entry
    gains = counts["gains_taken"] + counts["gains_held"]
    losses = counts["losses_taken"] + counts["losses_held"]
    return {
        **{name: int(n) for name, n in counts.items()},
        "no_bar": no_bar,
        "share_gains": counts["gains_taken"] / gains if gains else None,
        "share_losses": counts["losses_taken"] / losses if losses else None,
    }


def other_exits(trades: Sequence[OwnTrade], bars: Mapping[str, pd.DataFrame], seed: int) -> dict:
    """The same entries with the owner's holding times dealt out again, in daily bars.

    Both sides leave at the close of a day: the owner's own day, and the day the dealt time gives.
    A trade counts when every one of the holding times ends inside its market's bars.
    """
    held = []
    for t in trades:
        table = bars.get(t.symbol)
        if table is None:
            continue
        days = table["ts"].to_numpy() // 86_400
        first, last = (
            np.searchsorted(days, int(x.timestamp()) // 86_400) for x in (t.opened, t.closed)
        )
        if last < len(days):
            held.append((t, table["close"].to_numpy(), int(first), int(last - first)))
    lengths = [h[3] for h in held]
    while held and (kept := [h for h in held if h[2] + max(lengths) < len(h[1])]) != held:
        held, lengths = kept, [h[3] for h in kept]
    if len(held) < 2:
        return {"trades": len(held)}
    # results[i, j]: trade i with the holding time of trade j.
    results = np.array(
        [
            [100 * t.side * (close[first + n] / t.entry - 1) for n in lengths]
            for t, close, first, _ in held
        ]
    )
    own = float(np.trace(results) / len(held))
    rng = np.random.default_rng(seed)
    rows = np.arange(len(held))
    dealt = np.array([results[rows, rng.permutation(len(held))].mean() for _ in range(DRAWS)])
    return {
        "trades": len(held),
        "own_pct": own,
        "dealt_pct": float(results.mean()),
        "low_pct": float(np.percentile(dealt, 2.5)),
        "high_pct": float(np.percentile(dealt, 97.5)),
    }
