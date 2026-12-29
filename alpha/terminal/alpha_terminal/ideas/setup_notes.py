"""What stands under the figures of a setup record: the order of its versions, a filter's effect,
and a hint when a setup is rare.

Why it is built this way: versions of one record are read side by side, so what they say together
belongs under the table and not in a tool of its own. A filter is read by the difference between
its two sides on the same market, and the range of that difference comes from drawn blocks of days
(`setup_lab.blocks`), because matches of one week are not separate events. Nothing here runs a rule
or writes a row: it reads the data that `setup_lab` gave, so no try is added.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from alpha_terminal.ideas.library import Record, Run
from alpha_terminal.setup_lab.blocks import block_days, paired_range
from alpha_terminal.setup_lab.controls import EVENTS, FEW_MATCHES, TRADES, kept_matches
from alpha_terminal.setup_lab.report import percent
from alpha_terminal.setup_lab.study import complete_returns, forward_returns

SEED = 7  # that of `setup_lab`
ANY = "any"
FILTER_WORDS = (
    "With the filter less its other side. A range that holds 0 cannot tell the two apart."
)
ANY_WORDS = (
    'The line "any" is not the sum of the two others: Setup Lab joins matches that lie within 10 '
    "bars, and each version joins its own."
)
ANY_OF_TRADES = (
    'The line "any" is not the sum of the two others: each version is counted by itself, as '
    "separate matches or, where its days lie close together, as trades that do not overlap."
)


def in_order_of_size(versions: Sequence) -> list:
    """Versions that are all numbers from the smallest to the largest; texts as the record has
    them. The figures decide no place, so no version stands first for being the best."""
    if all(isinstance(v, int | float) for v in versions):
        return sorted(versions)
    return list(versions)


def has_filter(versions: Sequence) -> bool:
    """Three texts with "any" last: with the filter, its other side, and both together."""
    texts = all(isinstance(v, str) for v in versions)
    return texts and len(versions) == 3 and versions[-1] == ANY


def _way(data: Mapping) -> str:
    return data.get("counted", EVENTS)


def filter_difference(
    record_id: str, df: pd.DataFrame, own: Mapping, other: Mapping, horizon: int
) -> dict:
    """The mean with the filter less the mean of its other side, its 95% range and both counts."""
    usable = forward_returns(df, own["warmup"], horizon, own["commission_pct"])
    positions, eligible = usable
    returns = np.full(len(df), np.nan)
    returns[positions] = eligible
    sides = [
        complete_returns(kept_matches(data["match_bars"], _way(data), horizon), usable)
        for data in (own, other)
    ]
    found: dict = {"counts": tuple(len(bars) for bars, _ in sides), "diff": None, "range": None}
    if min(found["counts"]):
        found["diff"] = float(sides[0][1].mean() - sides[1][1].mean())
        limits, blocks = paired_range(
            df["ts"].to_numpy(dtype=np.int64),
            returns,
            returns,
            *(np.isin(np.arange(len(df)), bars) for bars, _ in sides),
            block_days(horizon),
            f"filter|{record_id}|{own['symbol']}|{horizon}|{SEED}",
        )
        found["one_block"] = blocks < 2
        found["range"] = limits if min(found["counts"]) >= FEW_MATCHES else None
    return found


def _difference_line(head: str, names: Sequence[str], found: Mapping) -> str:
    counts = found["counts"]
    head = f'{head} "{names[0]}" less "{names[1]}"'
    ends = f"n={counts[0]} and {counts[1]}."
    if found["diff"] is None:
        empty = " and ".join(f'"{n}"' for n, count in zip(names, counts, strict=False) if not count)
        return f"{head}: no difference, because {empty} has no complete match; {ends}"
    if found["range"] is None:
        text = "no range, because the matches lie too close together in time"
        if not found["one_block"]:
            text = f"no range, because a side has fewer than {FEW_MATCHES} matches"
    else:
        low, high = found["range"]
        text = f"95% range {percent(low)} to {percent(high)}"
    return f"{head} {percent(found['diff'])}, {text}; {ends}"


def _of_one_market(
    record_id: str, names: Sequence[str], df: pd.DataFrame, own: Mapping, other: Mapping
) -> list[str]:
    return [
        _difference_line(
            f"{own['symbol']} h={h}:",
            names,
            filter_difference(record_id, df, own, other, h),
        )
        for h in own["horizons"]
    ]


def filter_lines(
    record_id: str,
    run: Run,
    bars: Mapping[str, pd.DataFrame],
    looks: Sequence[tuple[str, object, Mapping]],
) -> list[str]:
    """What the filter of a record did, one line for each market and horizon; else nothing.

    `looks` holds the market, the version and the data of `setup_lab` for each run that was made.
    A market has lines when both sides of the filter were run on it.
    """
    names, lines = run.versions, []
    if not has_filter(names):
        return []
    made = {(market, version): data for market, version, data in looks}
    for market in dict.fromkeys(market for market, *_ in looks):
        sides = [made.get((market, name)) for name in names[:2]]
        if all(sides):
            lines += _of_one_market(record_id, names, bars[market], *sides)
    trades = any(_way(data) == TRADES for data in made.values())
    return [FILTER_WORDS, *lines, ANY_OF_TRADES if trades else ANY_WORDS] if lines else []


def _fewest(data: Mapping) -> int:
    """The matches of a run; as trades, those of the horizon that has the fewest."""
    if _way(data) != TRADES:
        return len(data["match_bars"])
    return min(row["n"] for row in data["horizons"].values())


def few_matches(record: Record, looks: Sequence[Mapping]) -> list[str]:
    """The way to all stocks, when a market gave few matches and the record is made for all."""
    if "all stocks" not in record.run.data_note:
        return []
    if all(_fewest(data) >= FEW_MATCHES for data in looks):
        return []
    return [f'Few matches here. Ask for all stocks: run_idea("{record.id}", group="stocks").']
