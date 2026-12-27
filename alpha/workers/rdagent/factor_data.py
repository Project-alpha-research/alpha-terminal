"""The data files RD-Agent's factor code reads, and the check that a factor uses no later day.

Adapted from Project-ALPHA `workers/rdagent/alpha_factor_data.py` (same HDF layout, same prefix
idea). Changed: no reserved year, the cut days are fractions of the job's own days, and the check
counts instead of stopping at the first difference, because it is a flag and never a stop.

    python factor_data.py <job folder>      # panel/*.parquet -> factor_data/
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import sandbox

FIELDS = ("open", "close", "high", "low", "volume")
# The same five cut days as ALPHA's own panel test (`research/panel_test.py`).
CUT_FRACTIONS, CUT_COUNT = (0.2, 0.9), 5
NOISE = 10
DEBUG_DAYS = 500  # RD-Agent's coder tries its code on this shorter piece first
README = """# Daily price and volume data

{markets} markets, {days} UTC days, {first} to {last}. Read it with
`pd.read_hdf('daily_pv.h5', key='data')`: a DataFrame with a sorted (datetime, instrument) index.

| Field | Meaning |
| --- | --- |
| $open, $high, $low, $close | the day's prices, adjusted for splits |
| $volume | the day's volume |
| $factor | 1.0 always |

Row t is the bar of UTC day t and is known at its close. Every market has a row on every day from
the first day to its own last bar. A day without a bar is a row of nulls; nothing is filled in.

The code runs as one process: it cannot start another one, has no network and writes only into its
own folder.
"""


def long_frame(panel: Path) -> pd.DataFrame:
    wide = {name: pd.read_parquet(panel / f"{name}.parquet") for name in FIELDS}
    frame = pd.concat(
        {f"${name}": table.stack(future_stack=True) for name, table in wide.items()}, axis=1
    )
    frame.index.names = ["datetime", "instrument"]
    last = wide["close"].apply(pd.Series.last_valid_index)
    ends = frame.index.get_level_values("instrument").map(last)
    frame = frame[frame.index.get_level_values("datetime") <= ends].astype("float64")
    frame["$factor"] = 1.0
    return frame.sort_index()


def cut_days(days: pd.DatetimeIndex) -> list[pd.Timestamp]:
    positions = np.unique((np.linspace(*CUT_FRACTIONS, CUT_COUNT) * len(days)).astype(int))
    return [days[position] for position in positions]


def write_data(job: Path) -> None:
    """Write `factor_data/`: full, debug and one folder per cut day; a finished folder stays."""
    target = job / "factor_data"
    if target.exists():
        return
    frame = long_frame(job / "panel")
    stamps = frame.index.get_level_values("datetime")
    days = stamps.unique()
    parts = {"full": frame, "debug": frame[stamps >= days[-min(DEBUG_DAYS, len(days))]]}
    parts |= {f"cuts/{day:%Y-%m-%d}": frame[stamps <= day] for day in cut_days(days)}
    readme = README.format(
        markets=frame.index.get_level_values("instrument").nunique(),
        days=len(days),
        first=f"{days[0]:%Y-%m-%d}",
        last=f"{days[-1]:%Y-%m-%d}",
    )
    partial = job / "factor_data.partial"
    shutil.rmtree(partial, ignore_errors=True)
    for name, part in parts.items():
        (partial / name).mkdir(parents=True)
        part.to_hdf(partial / name / "daily_pv.h5", key="data", mode="w")
        if name in ("full", "debug"):
            (partial / name / "README.md").write_text(readme)
    partial.rename(target)


def wide_values(values: pd.DataFrame) -> pd.DataFrame:
    """A factor's output as days down, markets across; a ValueError says what is wrong with it."""
    if values.index.nlevels != 2 or len(values.columns) < 1:
        raise ValueError("the output needs a (datetime, instrument) index and one column")
    series = values.iloc[:, 0]
    if set(series.index.names) == {"datetime", "instrument"}:
        series = series.reorder_levels(["datetime", "instrument"])
    if series.index.has_duplicates:
        raise ValueError("the output has two values for one market on one day")
    table = pd.to_numeric(series).astype("float64").unstack()
    table.index = pd.to_datetime(table.index)
    if table.index.tz is not None:
        table.index = table.index.tz_convert("UTC").tz_localize(None)
    table.columns = [str(name) for name in table.columns]
    return table.sort_index()


def _run_on(code: str, data: Path, scratch: Path) -> pd.DataFrame | None:
    with tempfile.TemporaryDirectory(dir=scratch) as folder:
        work = Path(folder)
        (work / "factor.py").write_text(code)
        (work / "daily_pv.h5").symlink_to(data / "daily_pv.h5")
        if sandbox.run(work, data, "factor.py", quiet=True):
            return None
        try:
            return wide_values(sandbox.read_result(work / "result.h5"))
        except (OSError, ValueError, TypeError):
            return None


def _move(one: pd.DataFrame, other: pd.DataFrame, until: pd.Timestamp) -> float:
    """The largest change of a value up to `until`; infinite where only one side has a value.

    Changes of the size of rounding count as 0, measured on the factor's own scale: a rank does not
    care how small the numbers are, so a fixed smallest change would hide a factor of tiny values.
    """
    days = one.index.union(other.index)
    days = days[days <= until]
    names = one.columns.union(other.columns)
    left, right = (
        table.reindex(index=days, columns=names).replace([np.inf, -np.inf], np.nan).to_numpy()
        for table in (one, other)
    )
    known = ~np.isnan(left)
    if not np.array_equal(known, ~np.isnan(right)):
        return float("inf")
    left, right = left[known], right[known]
    if not left.size:
        return 0.0
    gaps, sizes = np.abs(left - right), np.maximum(np.abs(left), np.abs(right))
    return float(gaps[gaps > 1e-9 * sizes + 1e-12 * np.median(sizes)].max(initial=0.0))


def look_ahead(
    code: str, values: pd.DataFrame, cuts: Path, scratch: Path
) -> tuple[int, int, int, int]:
    """Run the code again with later days removed: (compared, changed, errors, not told apart).

    Some code gives other numbers on each run. It is run twice on the same cut data, and only a
    change of more than NOISE times what a mere repeat changes anywhere is put on the later days.
    A smaller one is counted as "not told apart", which the reading says in words: a factor that
    adds noise to a look ahead must never look like a clean one.
    """
    moves, repeats, errors = [], [], 0
    for data in sorted(cuts.iterdir()):
        day = pd.Timestamp(data.name)
        again = _run_on(code, data, scratch)
        if again is None:
            errors += 1
            continue
        moves.append(_move(values, again, day))
        if moves[-1]:
            repeat = _run_on(code, data, scratch)
            repeats.append(float("inf") if repeat is None else _move(again, repeat, day))
    noise = NOISE * max(repeats, default=0.0)
    flags = sum(move > noise for move in moves)
    unsure = sum(0 < move <= noise for move in moves)
    return len(moves) - unsure, flags, errors, unsure


if __name__ == "__main__":
    write_data(Path(sys.argv[1]))
