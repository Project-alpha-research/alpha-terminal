"""What a stock did after given moments: Setup Lab's own study, entered at the next daily open.

Why it is built this way: the moment of a filing is known only when it comes, so the match is the
last bar that began before it and the entry is the open after that, the first one a reader of the
filing could use. The figures, the random dates, the costs and the ledger row are Setup Lab's own.
Moments that crowd together are one event: one is used only when its bar lies more than
`CLUSTER_GAP_BARS` after the last one used. The bars are cut to begin at the first match, so the
random dates come from the same years. Later moments and later bars change no earlier match.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from alpha_terminal.company.filings import NEW_YORK, match_bars
from alpha_terminal.engine.split import last_third
from alpha_terminal.setup_lab.ahead import cut_counts
from alpha_terminal.setup_lab.controls import CLUSTER_GAP_BARS
from alpha_terminal.setup_lab.events import HORIZONS, KIND
from alpha_terminal.setup_lab.report import render
from alpha_terminal.setup_lab.study import SetupLabResult, look_key, read_horizons, record
from alpha_terminal.text import day as day_text

CLOSE_HOUR = 16  # New York


def spaced(bars: Sequence[int]) -> list[int]:
    """The bars more than `CLUSTER_GAP_BARS` after the last one kept, in time order."""
    kept: list[int] = []
    for bar in sorted(bars):
        if not kept or bar - kept[-1] > CLUSTER_GAP_BARS:
            kept.append(int(bar))
    return kept


def move_bars(bar_ts: np.ndarray, moments: Sequence[pd.Timestamp] | pd.Series) -> np.ndarray:
    """The bar in which New York could first trade on each moment, or -1 outside the bars.

    News before the close of 16:00 New York time moves the price on its own day, later news on the
    next day with a bar. The New York date is used, because an evening there is the next UTC day.
    """
    local = pd.DatetimeIndex(pd.Series(list(moments))).tz_convert(NEW_YORK)
    day = local.tz_localize(None).normalize()
    day = day.where(local.hour < CLOSE_HOUR, day + pd.Timedelta(days=1))
    wanted = day.as_unit("s").asi8
    found = np.searchsorted(bar_ts, wanted, side="left")
    inside = (found < len(bar_ts)) & (wanted >= bar_ts[0])
    return np.where(inside, found, -1)


def move_sizes(df: pd.DataFrame, moments: pd.Series) -> dict | None:
    """The mean high to low of the bars that hold the news, beside all other bars."""
    ts = df["ts"].to_numpy(dtype=np.int64)
    held = move_bars(ts, moments)
    own = np.zeros(len(df), dtype=bool)
    own[held[held >= 0]] = True
    if not own.any() or own.all():
        return None
    size = ((df["high"] - df["low"]) / df["open"]).to_numpy()
    earlier = ts < last_third(ts[0], ts[-1])

    def mean(mask: np.ndarray) -> float | None:
        return float(np.nanmean(size[mask])) if mask.any() else None

    return {
        "days": int(own.sum()),
        "own": mean(own),
        "other_days": int((~own).sum()),
        "others": mean(~own),
        "earlier": (mean(own & earlier), mean(~own & earlier)),
        "recent": (mean(own & ~earlier), mean(~own & ~earlier)),
    }


def _events(ts: np.ndarray, moments: pd.Series, found: np.ndarray, used: list[int]) -> list[dict]:
    """Each moment inside the bars; of several on one bar the first stands for all."""
    seen: set[int] = set()
    events = []
    for moment, bar in zip(moments, found, strict=True):
        if bar < 0:
            continue
        first = bar in used and bar not in seen
        seen.add(bar)
        entry = int(ts[bar + 1]) if bar + 1 < len(ts) else None
        events.append(
            {
                "known_from": moment.isoformat(),
                "match_ts": int(ts[bar]),
                "entry_ts": entry,
                "used": first,
            }
        )
    return events


def after_moments(
    symbol: str,
    df: pd.DataFrame,
    moments: pd.Series,
    *,
    event: str,
    found: str,
    lines: Sequence[str],
    accepted: pd.Series | None = None,
    commission_pct: float | None = None,
    seed: int = 7,
) -> SetupLabResult:
    """The returns after `moments` (UTC) on the bars of `df`, beside random dates.

    `event` is the name in the ledger, `found` the words before the number of moments, and `lines`
    say what an entry is. With `accepted` the size of the move on the day of the news is read too.
    """
    moments = pd.Series(moments).sort_values(ignore_index=True)
    whole = df["ts"].to_numpy(dtype=np.int64)
    bars = match_bars(whole, moments)
    inside = [int(b) for b in bars if b >= 0]
    used = spaced(inside)
    head = f"{found}: {len(moments)}, {moments.iloc[0]:%Y-%m-%d} to {moments.iloc[-1]:%Y-%m-%d}."
    if not used:
        text = f"{head} 0 of them lie inside the daily bars of {symbol}, so there are no figures."
        return SetupLabResult(text, {"symbol": symbol, "events": [], "horizons": {}})
    cut = df.iloc[used[0] :].reset_index(drop=True)
    stamps = whole[used]
    data = read_horizons(
        cut,
        lambda held: held["ts"].isin(stamps),
        symbol=symbol,
        warmup=0,
        commission_pct=commission_pct,
        horizons=HORIZONS,
        seed=seed,
    )
    matches, pct = data["match_bars"], data["commission_pct"]
    data |= {
        "event": event,
        "found": len(moments),
        "outside": len(moments) - len(inside),
        "too_close": len(inside) - len(used),
        "events": _events(whole, moments, bars, used),
        "move": None if accepted is None else move_sizes(cut, accepted),
    }
    key = look_key(cut, [KIND, symbol, event, matches, list(HORIZONS), pct, seed])
    options = {"event": event, "horizons": list(HORIZONS)}
    seen = cut_counts(data["lookahead"])
    again = record(KIND, data, len(HORIZONS), options, key, source="setup_lab", lookahead=seen)
    return SetupLabResult(_text(data, head, lines, again), data)


def _percent(value: float | None) -> str:
    return "none" if value is None else f"{value:.2%}"


def _move_lines(move: dict) -> list[str]:
    (own_then, other_then), (own_now, other_now) = move["earlier"], move["recent"]
    return [
        f"Mean size of the move, high to low: {_percent(move['own'])} on the {move['days']} days "
        f"of the news, {_percent(move['others'])} on the {move['other_days']} other days.",
        f"  earlier {_percent(own_then)} beside {_percent(other_then)} | "
        f"recent {_percent(own_now)} beside {_percent(other_now)}",
        "News after the New York close moves the price on two bars, because a bar ends at 00:00 "
        "UTC and holds late trading; the second one is read here. Sizes are in percent of the "
        "open.",
    ]


def _text(data: dict, head: str, lines: Sequence[str], again: bool) -> str:
    left_out = [
        (data["too_close"], f"closer than {CLUSTER_GAP_BARS} bars to the one before"),
        (data["outside"], "outside the bars"),
    ]
    reasons = ", ".join(f"{count} {why}" for count, why in left_out if count)
    said = f"{head} The study uses {len(data['match_bars'])}."
    if reasons:
        said += f" Left out: {reasons}."
    text = [
        said,
        *lines,
        f"The bars begin at the first match, {day_text(data['bars_from'])}, so the random dates "
        "come from the same years.",
        *(_move_lines(data["move"]) if data["move"] else []),
        render(data, again),
    ]
    return "\n".join(text)
