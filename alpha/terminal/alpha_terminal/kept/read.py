"""Read the kept screener days back: as text for one symbol, or as columns on its bars.

Why it is built this way: a kept value was known only from the moment its answer came, so
`kept_on` compares that moment with the end of each bar and never with the bar's date. A day file
that cannot be read is named and the other days are still read.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import get_close_matches
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from alpha_terminal.kept.store import COLUMNS_NAME, screener_folder

OPTION_COLUMNS = ("opt_atm_iv", "opt_iv_rank", "opt_skew", "opt_pc_ratio")
STALE_AFTER = pd.Timedelta(days=5)
# These three limits keep the printed text below 3,000 characters.
MAX_DAYS = 12
MAX_COLUMNS = 6
_NAME_CHARS, _CELL_CHARS = 40, 12
_BAR_COLUMNS = frozenset({"ts", "open", "high", "low", "close", "volume"})


class KeptError(ValueError):
    """The kept days cannot answer; the message is a plain sentence that says why."""


@dataclass(frozen=True)
class _Kept:
    rows: pd.DataFrame  # one row per kept day, oldest first: `received_at` and the columns
    columns: list[str]
    note: str


def kept_since(symbol: str, columns: str | Sequence[str] | None = None) -> str:
    """How the kept values of `symbol` changed; the option columns when none are named."""
    try:
        kept = _read(symbol, columns)
    except KeptError as error:
        return str(error)
    rows, shown = kept.rows, kept.columns[:MAX_COLUMNS]
    days = rows["received_at"].dt.strftime("%Y-%m-%d")
    first, last = days.iloc[0], days.iloc[-1]
    gaps = len(set(pd.bdate_range(first, last).strftime("%Y-%m-%d")) - set(days))
    lines = [
        f"{symbol}: kept {first} to {last}, {_count(len(rows), 'day')} (UTC). "
        f"{_count(gaps, 'weekday')} between them {'has' if gaps == 1 else 'have'} no row."
    ]
    labels = _labels()
    lines += [_summary(name, labels.get(name), rows[name], days) for name in shown]
    if len(kept.columns) > len(shown):
        lines.append(
            f"{len(kept.columns) - len(shown)} more columns are not shown; "
            f"ask for at most {MAX_COLUMNS} in one call."
        )
    newest = rows.tail(MAX_DAYS)
    lines.append(f"Newest {len(newest)} of {_count(len(rows), 'day')}, columns in the same order:")
    for at, day in days.tail(MAX_DAYS).items():
        lines.append(f"{day}: " + ", ".join(_text(rows.at[at, c], _CELL_CHARS) for c in shown))
    if kept.note:
        lines.append(kept.note)
    lines.append(
        f"Kept since {first}. Nothing exists before it, "
        "so a test on this data can only begin there."
    )
    return "\n".join(lines)


def kept_on(df: pd.DataFrame, symbol: str, columns: str | Sequence[str]) -> pd.DataFrame:
    """A copy of the bars with the kept values added, each only on bars that ended after it came.

    So a trade on a value is a trade at the next open. `attrs["note"]` names days not read.
    """
    kept = _read(symbol, columns)
    taken = [name for name in kept.columns if name in _BAR_COLUMNS and name in df.columns]
    if taken:
        raise KeptError(
            f"The bars already have a column {taken[0]}. Rename it in the bars first, "
            "so that the kept values do not replace it."
        )
    start = pd.to_datetime(df["ts"], unit="s", utc=True)
    steps = start.diff()
    # The smallest of the most common distances: two bars over a weekend do not stretch a day.
    usual = steps[steps > pd.Timedelta(0)].mode()
    # One bar alone has no known length, so only what came before its start is on it.
    end = start + (usual.iloc[0] if len(usual) else pd.Timedelta(0))
    received = kept.rows["received_at"]
    at = received.searchsorted(end, side="right") - 1
    # Position -1 (nothing came yet) is not in the index, so `reindex` leaves it empty.
    age = start.reset_index(drop=True) - received.reindex(at).reset_index(drop=True)
    at = np.where(age > STALE_AFTER, -1, at)
    out = df.copy()
    for name in kept.columns:
        out[name] = kept.rows[name].reindex(at).to_numpy()
    if kept.note:
        out.attrs["note"] = " ".join(s for s in (df.attrs.get("note"), kept.note) if s)
    return out


def _read(symbol: str, columns: str | Sequence[str] | None) -> _Kept:
    files = sorted(screener_folder().glob("*.parquet"))
    if not files:
        raise KeptError(
            "No screener copy is kept yet; the daily scan (alpha-terminal scan) keeps the first."
        )
    held: dict[Path, list[str]] = {}
    parts: list[pd.DataFrame] = []
    damaged: list[str] = []
    asked = [columns] if isinstance(columns, str) else list(dict.fromkeys(columns or ()))
    for path in files:
        try:
            held[path] = pq.read_schema(path).names
            wanted = [c for c in asked or OPTION_COLUMNS if c in held[path]]
            wanted = ["received_at", *(c for c in wanted if c != "received_at")]
            part = pd.read_parquet(path, columns=wanted, filters=[("symbol", "==", symbol)])
        # ValueError: pyarrow's own errors for a file that is not whole parquet.
        except (OSError, ValueError):
            held.pop(path, None)
            damaged.append(path.stem)
            continue
        parts.append(part)
    note = _damage(damaged)
    if not parts:
        raise KeptError(note)
    known = {name for names in held.values() for name in names} - {"symbol", "received_at"}
    unknown = [name for name in asked if name not in known]
    if unknown:
        raise KeptError(
            f"No column {unknown[0][:_NAME_CHARS]} is kept. {_nearest(unknown[0], known)}"
        )
    rows = pd.concat([part for part in parts if len(part)] or parts[:1], ignore_index=True)
    if rows.empty:
        symbols = {s for path in held for s in pd.read_parquet(path, columns=["symbol"])["symbol"]}
        raise KeptError(f"No row is kept for {symbol[:_NAME_CHARS]}. {_nearest(symbol, symbols)}")
    names = asked or [name for name in OPTION_COLUMNS if name in known]
    return _Kept(rows.reindex(columns=["received_at", *names]), names, note)


def _nearest(name: str, known: set[str]) -> str:
    # Symbols are upper case and columns lower case, so the case of the question does not count.
    by_case = {item.casefold(): item for item in sorted(known)}
    found = get_close_matches(name.casefold(), by_case, n=3, cutoff=0.5)
    return (
        f"The nearest names: {', '.join(by_case[f] for f in found)}."
        if found
        else ("No kept name is near it.")
    )


def _damage(days: list[str], folder: str = "kept/screener") -> str:
    if not days:
        return ""
    more = ", ..." if len(days) > 3 else ""
    return (
        f"{_count(len(days), 'day file')} cannot be read ({', '.join(days[:3])}{more}); "
        f"restore the folder {folder} from the daily backup."
    )


def _labels() -> dict[str, str]:
    try:
        listed = json.loads((screener_folder() / COLUMNS_NAME).read_bytes())
    except (OSError, ValueError):
        return {}  # the column's own name is shown
    rows = [row for row in listed if isinstance(row, dict)] if isinstance(listed, list) else []
    return {row["col"]: row["label"] for row in rows if row.get("col") and row.get("label")}


def _summary(name: str, label: str | None, values: pd.Series, days: pd.Series) -> str:
    title = (
        name[:_NAME_CHARS]
        if label is None
        else f"{str(label)[:_NAME_CHARS]} ({name[:_NAME_CHARS]})"
    )
    present = values.dropna()
    if present.empty:
        return f"{title}: no value on any kept day."
    first, newest = present.iloc[0], present.iloc[-1]
    line = (
        f"{title}: first {_text(first)} on {days[present.index[0]]}, "
        f"newest {_text(newest)} on {days[present.index[-1]]}"
    )
    if not all(_is_number(value) for value in present):
        return f"{line}."
    # Rounded, so 0.44 - 0.40 is 0.04 and equal values change by 0.
    change = round(newest - first, 10)
    sign = "-" if change < 0 else "+"
    return (
        f"{line}, lowest {_text(present.min())}, highest {_text(present.max())}, "
        f"change {sign}{_text(abs(change))}."
    )


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float, np.number)) and not isinstance(value, bool)


def _text(value: object, width: int = _NAME_CHARS) -> str:
    if pd.isna(value):
        return "none"
    if not _is_number(value):
        return str(value)[:width]
    if value and abs(value) < 0.01:
        return f"{value:.3g}"
    whole, _, digits = f"{value:,.4f}".partition(".")
    return f"{whole}.{digits.rstrip('0').ljust(2, '0')}"


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"
