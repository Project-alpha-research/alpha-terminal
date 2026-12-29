"""Ten more indicators for the chart: thin glue over `alpha_patterns`.

On price: flags, head and shoulders, harmonics, wedges, triple taps, support and resistance.
Below it: CMMA, Hawkes volatility, volume spread and permutation entropy.

A pattern draws one flat level from the bar where it was known, for `HOLD` bars or until the next
one in its direction, with one column for each direction. The carried functions are called as they
are, but three of them answer for the whole series they are given, so an earlier answer can change
when bars are added: head and shoulders, harmonics and wedges. Each of those is called here in a
way that gives, at each bar, the answer known at that bar's close; the function says how (for head
and shoulders, `chart_head_shoulders`).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace

import numpy as np
import pandas as pd
from lse_terminal.contracts import indicator

from alpha_core import DataError
from alpha_patterns import (
    OHLCV,
    DCExtreme,
    FlagPattern,
    HSConfig,
    TripleTapConfig,
    WedgeConfig,
    cmma,
    detect_flags_trendline,
    detect_harmonics,
    detect_triple_taps,
    detect_wedges,
    directional_change,
    hawkes_process,
    log_atr,
    permutation_entropy,
    support_resistance_levels,
    vsa_indicator,
    wedge_lines,
)
from alpha_terminal.chart_bars import draw_levels, empty, need_setting, need_volume, read_bars
from alpha_terminal.chart_head_shoulders import head_shoulders_as_seen

HOLD = 60
#: Support and resistance, and head and shoulders with a short lookback, are too slow on 5,000 bars,
#: so both draw this many. Their titles say so: the terminal's list shows a title, no description.
NEWEST = 1500


def _whole(default: int, low: int, high: int) -> dict:
    return {"type": "int", "default": default, "min": low, "max": high}


def _number(default: float, low: float, high: float) -> dict:
    return {"type": "float", "default": default, "min": low, "max": high}


def _bar_that_left(flag: FlagPattern, log_closes: np.ndarray) -> int | None:
    """The first of the confirming bar and the 10 after it that closes beyond the flag's line."""
    bars = np.arange(flag.confirmed_index, min(flag.confirmed_index + 11, log_closes.size))
    side = "resist" if flag.bullish else "support"
    line = getattr(flag, f"{side}_slope") * (bars - flag.tip_index)
    past = log_closes[bars] - (getattr(flag, f"{side}_intercept") + line)
    left = bars[past > 0 if flag.bullish else past < 0]
    return int(left[0]) if left.size else None


@indicator("alpha_flags", title="ALPHA Flags", params={"order": _whole(10, 3, 50)})
def alpha_flags(df: pd.DataFrame, order: int = 10) -> pd.DataFrame:
    """The close that broke out of a flag or pennant, up or down.

    `order` is the number of bars on each side of a pole's ends. The fit is in log price. The
    author's rule reads the line one bar further on, too early; the chart waits for the real close
    beyond the line, 10 bars at most.
    """
    need_setting("ALPHA Flags", "order", order, least=3)
    columns = ("flag_bullish", "flag_bearish")
    bars = read_bars(df, "ALPHA Flags")
    if bars is None:
        return empty(df, columns)
    logs, events = np.log(bars.close), []
    for flag in detect_flags_trendline(logs, order=order):
        bar = _bar_that_left(flag, logs)
        if bar is not None:
            events.append((bar, columns[0 if flag.bullish else 1], bars.close[bar]))
    return draw_levels(df, columns, events, HOLD)


@indicator(
    "alpha_head_shoulders",
    title="ALPHA Head and Shoulders (newest 1,500 bars)",
    params={"lookback": _whole(5, 2, 50), "head_pct": _number(2.0, 0.1, 50.0)},
)
def alpha_head_shoulders(
    df: pd.DataFrame, lookback: int = 5, head_pct: float = 2.0
) -> pd.DataFrame:
    """The neckline's price on the bar that confirmed the right shoulder.

    Bullish is the inverse shape. The head passes both shoulders by at least `head_pct` percent.
    Each head is drawn once. Only the newest 1,500 bars are drawn.
    """
    need_setting("ALPHA Head and Shoulders", "lookback", lookback, least=1)
    need_setting("ALPHA Head and Shoulders", "head_pct", head_pct, above=0)
    columns = ("hs_bullish", "hs_bearish")
    bars = read_bars(df, "ALPHA Head and Shoulders")
    if bars is None:
        return empty(df, columns)
    events = []
    for direction in ("bullish", "bearish"):
        cfg = HSConfig(direction=direction, lookback=lookback, head_prominence=head_pct / 100.0)
        # A level drawn in the newest bars can be `HOLD` bars old and its shape two gaps longer.
        begin = max(0, len(bars) - NEWEST - HOLD - 2 * (cfg.gap_max + cfg.lookback))
        for offset, e in head_shoulders_as_seen(bars.slice(begin, len(bars)), cfg):
            slope = (e.n2_price - e.n1_price) / (e.n2_index - e.n1_index)
            neckline = e.n2_price + slope * (e.confirmed_index - e.n2_index)
            events.append((begin + offset + e.confirmed_index, f"hs_{direction}", neckline))
    out = draw_levels(df, columns, events, HOLD)
    out.iloc[:-NEWEST] = np.nan
    return out


@indicator(
    "alpha_harmonics",
    title="ALPHA Harmonics",
    params={"sigma_pct": _number(2.0, 0.1, 50.0), "max_error": _number(0.2, 0.01, 2.0)},
)
def alpha_harmonics(
    df: pd.DataFrame, sigma_pct: float = 2.0, max_error: float = 0.2
) -> pd.DataFrame:
    """The price of point D of an XABCD pattern, on the bar that prints it.

    A turn counts once price has retraced `sigma_pct` percent from it. The scan stops at the last
    turn it is given, so a D after it would appear only when the next turn came. One turn past the
    last bar keeps the scan going to the end; no pattern can use it.
    """
    need_setting("ALPHA Harmonics", "sigma_pct", sigma_pct, above=0, below=100)
    need_setting("ALPHA Harmonics", "max_error", max_error, above=0)
    columns = ("harmonic_bullish", "harmonic_bearish")
    bars = read_bars(df, "ALPHA Harmonics")
    turns = [] if bars is None else directional_change(bars, sigma=sigma_pct / 100.0)
    if bars is None or not turns:
        return empty(df, columns)
    past_the_end = DCExtreme(len(bars), len(bars), turns[-1].price, turns[-1].kind)
    scan = detect_harmonics(bars, [*turns, past_the_end], error_threshold=max_error)
    events = [
        (p.confirmed_index, columns[0], bars.low[p.d])
        if p.bullish
        else (p.confirmed_index, columns[1], bars.high[p.d])
        for p in scan.patterns
    ]
    return draw_levels(df, columns, events, HOLD)


def _with_one_more_bar(bars: OHLCV) -> OHLCV:
    """The bars and a copy of the last close as one bar after them."""
    close = bars.close[-1]
    more = {name: np.append(getattr(bars, name), close) for name in ("open", "high", "low")}
    return replace(
        bars,
        ts=np.append(bars.ts, bars.ts[-1] + 1.0),
        close=np.append(bars.close, close),
        volume=np.append(bars.volume, 0.0),
        **more,
    )


@indicator(
    "alpha_wedges",
    title="ALPHA Wedges",
    params={
        "lookback": _whole(5, 1, 50),
        "min_span": _whole(20, 4, 250),
        "unbroken_only": _whole(0, 0, 1),
    },
)
def alpha_wedges(
    df: pd.DataFrame, lookback: int = 5, min_span: int = 20, unbroken_only: int = 0
) -> pd.DataFrame:
    """The line that price must close beyond, at the bar that confirmed the wedge.

    A falling wedge draws its upper line as bullish, a rising wedge its lower line as bearish, and
    a symmetrical one draws both. The detector checks the closes up to the wedge's last anchor, not
    up to the bar that confirmed it, so price may already have left it; `unbroken_only` 1 leaves
    out such a wedge. Lines that have met or crossed by the confirming bar are never drawn.

    The detector leaves out a wedge confirmed on the last bar, so it is given one bar more, and
    whatever that bar confirms is dropped.
    """
    need_setting("ALPHA Wedges", "lookback", lookback, least=1)
    need_setting("ALPHA Wedges", "min_span", min_span, least=4, most=WedgeConfig.max_span)
    columns = ("wedge_bullish", "wedge_bearish")
    bars = read_bars(df, "ALPHA Wedges")
    if bars is None:
        return empty(df, columns)
    events = []
    for wedge in detect_wedges(
        _with_one_more_bar(bars), WedgeConfig(lookback=lookback, min_span=min_span)
    ):
        known = wedge.confirmed_index
        if known >= len(bars):
            continue
        upper, lower = wedge_lines(wedge, known + 1)
        if upper[known] <= lower[known]:
            continue
        after = slice(wedge.end_index + 1, known + 1)
        closes = bars.close[after]
        if unbroken_only and ((closes > upper[after]) | (closes < lower[after])).any():
            continue
        if wedge.kind != "rising":
            events.append((known, columns[0], upper[known]))
        if wedge.kind != "falling":
            events.append((known, columns[1], lower[known]))
    return draw_levels(df, columns, events, HOLD)


def _upside_down(bars: OHLCV) -> OHLCV:
    """One over each price: highs become lows, and equal steps in percent stay equal."""
    return replace(
        bars, open=1 / bars.open, high=1 / bars.low, low=1 / bars.high, close=1 / bars.close
    )


def _tapped_levels(
    bars: OHLCV, cfg: TripleTapConfig, unbroken_only: int
) -> Iterator[tuple[int, float]]:
    """`(confirmed_index, level)` of each three lows; `unbroken_only` asks that the closes held."""
    for taps in detect_triple_taps(bars, cfg):
        closes = bars.close[taps.tap_indices[0] : taps.confirmed_index + 1]
        if unbroken_only and closes.min() < taps.level * (1 - cfg.tolerance):
            continue
        yield taps.confirmed_index, taps.level


@indicator(
    "alpha_triple_tap",
    title="ALPHA Triple Tap",
    params={
        "lookback": _whole(5, 1, 50),
        "tolerance_pct": _number(2.0, 0.1, 20.0),
        "gap_min": _whole(12, 1, 250),
        "unbroken_only": _whole(0, 0, 1),
    },
)
def alpha_triple_tap(
    df: pd.DataFrame,
    lookback: int = 5,
    tolerance_pct: float = 2.0,
    gap_min: int = 12,
    unbroken_only: int = 0,
) -> pd.DataFrame:
    """The level that three swing lows (bullish) or three swing highs (bearish) tapped.

    No low may be lower than the one before it; for highs, none may be higher. Only the taps are
    compared, so a close may have broken the level between the taps. `unbroken_only` 1 leaves out
    a level that a close passed by more than `tolerance_pct` percent, from the first tap to the bar
    that confirmed the third.

    The detector knows lows only, so the highs are its answer for the same bars upside down.
    """
    need_setting("ALPHA Triple Tap", "lookback", lookback, least=1)
    need_setting("ALPHA Triple Tap", "tolerance_pct", tolerance_pct, above=0)
    need_setting("ALPHA Triple Tap", "gap_min", gap_min, least=1, most=TripleTapConfig.gap_max)
    columns = ("triple_tap_bullish", "triple_tap_bearish")
    bars = read_bars(df, "ALPHA Triple Tap")
    if bars is None:
        return empty(df, columns)
    cfg = TripleTapConfig(lookback=lookback, tolerance=tolerance_pct / 100.0, gap_min=gap_min)
    events = [
        (known, columns[0], level) for known, level in _tapped_levels(bars, cfg, unbroken_only)
    ]
    events += [
        (known, columns[1], 1 / level)
        for known, level in _tapped_levels(_upside_down(bars), cfg, unbroken_only)
    ]
    return draw_levels(df, columns, events, HOLD)


@indicator(
    "alpha_support_resistance",
    title="ALPHA Support and Resistance (newest 1,500 bars)",
    params={"lookback": _whole(120, 10, 500), "atr_mult": _number(3.0, 0.1, 20.0)},
)
def alpha_support_resistance(
    df: pd.DataFrame, lookback: int = 120, atr_mult: float = 3.0
) -> pd.DataFrame:
    """The nearest prices below and above the close where the last `lookback` closes gathered.

    In that window newer closes count more: the oldest counts 1% of the newest. Only the newest
    1,500 bars are drawn. The levels are found again at every bar, so a level is never held: a side
    with no level at a bar is a gap. A larger `atr_mult` gives fewer levels.
    """
    title = "ALPHA Support and Resistance"
    need_setting(title, "lookback", lookback, least=2)
    need_setting(title, "atr_mult", atr_mult, above=0)
    columns = ("support", "resistance")
    bars = read_bars(df, title)
    if bars is None or len(bars) <= lookback:
        return empty(df, columns)
    start = max(0, len(bars) - NEWEST - lookback)
    newest = bars.slice(start, len(bars))
    try:
        found = support_resistance_levels(newest, lookback=lookback, atr_mult=atr_mult)
    except DataError as error:
        # The settings and the bars are valid by now: what is left is a window of equal closes.
        raise ValueError(
            f"{title} cannot draw a market whose close did not move for {lookback} bars. "
            "Use a longer lookback."
        ) from error
    out = empty(df, columns)
    support, resistance = (out[column].to_numpy(copy=True) for column in columns)
    for i, levels in enumerate(found):
        if levels is None:
            continue
        close = newest.close[i]
        support[start + i] = max(levels[levels <= close], default=np.nan)
        resistance[start + i] = min(levels[levels > close], default=np.nan)
    return pd.DataFrame({"support": support, "resistance": resistance}, index=df.index)


@indicator(
    "alpha_cmma",
    title="ALPHA CMMA",
    params={"lookback": _whole(20, 2, 500), "atr_lookback": _whole(168, 1, 1000)},
    overlay=False,
)
def alpha_cmma(df: pd.DataFrame, lookback: int = 20, atr_lookback: int = 168) -> pd.DataFrame:
    """How far the close is from its mean, in average true ranges over the root of `lookback`."""
    need_setting("ALPHA CMMA", "lookback", lookback, least=2)
    need_setting("ALPHA CMMA", "atr_lookback", atr_lookback, least=1)
    bars = read_bars(df, "ALPHA CMMA")
    if bars is None or len(bars) < max(lookback, atr_lookback):
        return empty(df, ("cmma",))
    with np.errstate(divide="ignore", invalid="ignore"):  # a market with no range is a gap
        values = cmma(bars, lookback=lookback, atr_lookback=atr_lookback)
    return pd.DataFrame({"cmma": values}, index=df.index)


@indicator(
    "alpha_hawkes",
    title="ALPHA Hawkes Volatility",
    params={"kappa": _number(0.1, 0.001, 5.0), "atr_lookback": _whole(336, 2, 1000)},
    overlay=False,
)
def alpha_hawkes(df: pd.DataFrame, kappa: float = 0.1, atr_lookback: int = 336) -> pd.DataFrame:
    """Bar ranges added up, with older ones fading at rate `kappa`.

    Each range is measured against the average of the last `atr_lookback`, so the line starts when
    that average is full.
    """
    need_setting("ALPHA Hawkes Volatility", "kappa", kappa, above=0)
    need_setting("ALPHA Hawkes Volatility", "atr_lookback", atr_lookback, least=1)
    bars = read_bars(df, "ALPHA Hawkes Volatility")
    if bars is None:
        return empty(df, ("hawkes",))
    with np.errstate(divide="ignore", invalid="ignore"):  # a market with no range is a gap
        ranges = np.log(bars.high / bars.low) / log_atr(bars, atr_lookback)
    ranges[: atr_lookback - 1] = np.nan
    return pd.DataFrame({"hawkes": hawkes_process(ranges, kappa=kappa)}, index=df.index)


@indicator(
    "alpha_volume_spread",
    title="ALPHA Volume Spread",
    params={"norm_lookback": _whole(168, 3, 1000)},
    overlay=False,
)
def alpha_volume_spread(df: pd.DataFrame, norm_lookback: int = 168) -> pd.DataFrame:
    """How much wider (above 0) or narrower a bar is than its volume predicts."""
    title = "ALPHA Volume Spread"
    need_setting(title, "norm_lookback", norm_lookback, least=3)
    need_volume(df, title)
    bars = read_bars(df, title)
    if bars is None or len(bars) < 2 * norm_lookback:
        return empty(df, ("volume_spread",))
    with np.errstate(divide="ignore", invalid="ignore"):  # a stretch without volume is a gap
        values = vsa_indicator(bars, norm_lookback=norm_lookback)
    return pd.DataFrame({"volume_spread": values}, index=df.index)


@indicator(
    "alpha_entropy",
    title="ALPHA Permutation Entropy",
    params={"d": _whole(3, 2, 5), "mult": _whole(28, 1, 100)},
    overlay=False,
)
def alpha_entropy(df: pd.DataFrame, d: int = 3, mult: int = 28) -> pd.DataFrame:
    """How random the order of recent closes is: 0 is a regular order, 1 is a random one.

    It counts the orders of `d` closes in a row, over the last `d! * mult` of them.
    """
    need_setting("ALPHA Permutation Entropy", "d", d, least=2)
    need_setting("ALPHA Permutation Entropy", "mult", mult, least=1)
    bars = read_bars(df, "ALPHA Permutation Entropy")
    if bars is None or len(bars) < d:
        return empty(df, ("entropy",))
    return pd.DataFrame({"entropy": permutation_entropy(bars.close, d=d, mult=mult)}, df.index)
