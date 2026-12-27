"""What a published effect earned before and after it was published, as background to read.

The monthly returns of 212 effects were rebuilt by Chen and Zimmermann (Open Source Asset Pricing)
and are one file on this computer. The file does not hold the end of the paper's own years, so
those come from the library's record of the same signal.

Why it is built this way: these returns were rebuilt today from a corrected history, so they were
known on none of the days they speak of. The answer is therefore text and a few summary figures; no
month leaves this module, and nothing here can be joined to bars. Missing months are counted and
never filled. The table of shares left is there to look at: no share is applied to anything.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from difflib import get_close_matches

import numpy as np
import pandas as pd

from alpha_terminal.engine import ENGINE_NAME, ENGINE_VERSION
from alpha_terminal.engine.ledger import LedgerError, append_row
from alpha_terminal.ideas.library import Record, load_records
from alpha_terminal.local_data import LocalDataError, data_dir, read_table
from alpha_terminal.reports.words import NOT_DEFINED, text_table

KIND = "published"
FOLDER = "main/context/osap/portfolios"
PLAIN_NAMES = {
    "momentum": "Mom12m",
    "value": "BM",
    "size": "Size",
    "reversal": "STreversal",
    "52-week high": "High52",
}
LAGS = 6
SHARES = (1.0, 0.75, 0.5, 0.25, 0.0)
MAX_LISTED = 10
_NAME_CHARS = 40
STRETCHES = {
    "before": "Before the paper's years",
    "sample": "The paper's own years",
    "between": "After them, to publication",
    "after": "After publication",
}
FLATTERS = "The paper chose its own years after it saw them, so their mean flatters."
SCALE = (
    "Across many effects McLean and Pontiff (2016, Journal of Finance 71(1)) found lower returns "
    "after publication, by an amount that differs a lot from effect to effect."
)


@dataclass(frozen=True)
class PublishedReturns:
    text: str
    data: dict

    def __str__(self) -> str:
        return self.text


# --- the file and the record -----------------------------------------------------------------


def _read_newest() -> tuple[str, pd.DataFrame]:
    """The release and the table of the newest file; 2026.10 is newer than 2026.9."""
    folder = data_dir() / FOLDER
    releases = [path.stem for path in folder.glob("*.parquet")]
    if not releases:
        raise LocalDataError(f"This computer has no file of published returns in {folder}.")
    release = max(releases, key=lambda name: [int(part) for part in re.findall(r"\d+", name)])
    return release, read_table(f"{FOLDER}/{release}.parquet", checked=True)


def _find(name: str) -> Record | str:
    """The one record that fits, or the text that says why there is not one."""
    records = {r.imported.source_id: r for r in load_records("all") if r.imported is not None}
    asked = name.strip().casefold()
    by_case = {signal.casefold(): record for signal, record in records.items()}
    if asked in by_case:
        return by_case[asked]
    if PLAIN_NAMES.get(asked) in records:
        return records[PLAIN_NAMES[asked]]
    words = asked.split()
    fits = [r for r in records.values() if all(w in f"{r.name} {r.idea}".casefold() for w in words)]
    if len(fits) == 1:
        return fits[0]
    if fits:
        shown = [f"{r.imported.source_id}: {r.idea}" for r in fits[:MAX_LISTED]]
        head = f"{len(fits)} published effects fit. Name one, such as "
        return "\n".join([f'{head}published("{fits[0].imported.source_id}"):', *shown])
    known = by_case | {plain: records.get(signal) for plain, signal in PLAIN_NAMES.items()}
    near = [
        known[key].imported.source_id if key in by_case else key
        for key in get_close_matches(asked[:_NAME_CHARS], known, n=3, cutoff=0.5)
    ]
    hint = ", ".join(near) if near else f"none; the plain names are {', '.join(PLAIN_NAMES)}"
    return f"No published effect fits {name.strip()[:_NAME_CHARS]!r}; near names: {hint}."


# --- the figures -----------------------------------------------------------------------------


def _newey_west(returns: np.ndarray) -> float:
    """The error of the mean (Newey and West 1987, Econometrica 55(3)) with 6 lags."""
    n, off = len(returns), returns - returns.mean()
    total = off @ off / n
    for lag in range(1, min(LAGS, n - 1) + 1):
        total += 2 * (1 - lag / (LAGS + 1)) * (off[lag:] @ off[:-lag]) / n
    return math.sqrt(max(total, 0.0) / n)  # rounding can put a sum of zero just below it


def _figures(rows: pd.DataFrame) -> dict:
    """The figures of one stretch, in percent a year; only the count when it has no month."""
    returns = rows["return"].to_numpy(dtype=np.float64)
    if not len(returns):
        return {"months": 0, "mean": None, "range": None}
    out = {
        "months": len(returns),
        "years": [int(rows["year"].iloc[0]), int(rows["year"].iloc[-1])],
        "mean": float(returns.mean()) * 1200,
        "above": float((returns > 0).mean()) * 100,
        "spread": None,
        "error": None,
        "range": None,
    }
    if len(returns) > 1:  # one month alone has no spread, and its range would have no width
        error = _newey_west(returns) * 1200
        out["spread"] = float(returns.std(ddof=1)) * math.sqrt(12) * 100
        out["error"] = error
        out["range"] = [out["mean"] - 1.96 * error, out["mean"] + 1.96 * error]
    return out


def _measure(rows: pd.DataFrame, published_year: int, sample: tuple[int, int]) -> dict:
    """Every stretch of one signal. `rows` holds year, month (a period) and return, in order."""
    year, months = rows["year"], rows["month"]
    start, end = sample
    before = _figures(rows[year <= published_year])
    after = _figures(rows[year > published_year])
    left = None
    if before["months"] and after["months"] and before["mean"] > 0:
        left = after["mean"] / before["mean"] * 100
    return {
        "published_year": published_year,
        "sample": [start, end],
        "missing": (months.iloc[-1] - months.iloc[0]).n + 1 - len(rows),
        "before": before,
        "after": after,
        "left_pct": left,
        "stretches": {
            "before": _figures(rows[year < start]),
            "sample": _figures(rows[(year >= start) & (year <= end)]),
            "between": _figures(rows[(year > end) & (year <= published_year)]),
            "after": after,
        },
        "last_10_years": _figures(rows[months > months.iloc[-1] - 120]),
        "decades": {f"{ten}s": _figures(part) for ten, part in rows.groupby(year // 10 * 10)},
    }


# --- the words -------------------------------------------------------------------------------


def _pct(value: float | None, digits: int = 1) -> str:
    # Adding 0.0 turns a rounded -0.0 into 0.0.
    return NOT_DEFINED if value is None else f"{round(value, digits) + 0.0:.{digits}f}%"


def _first_line(data: dict) -> str:
    before, after, year = data["before"], data["after"], data["published_year"]
    until, later = f"up to and with its publication year {year}", "after it"
    told = [
        f"{_pct(part['mean'])} a year {when} ({part['months']} months)"
        if part["months"]
        else f"no month {when}"
        for part, when in ((before, until), (after, later))
    ]
    if not (before["months"] and after["months"]):
        end = "so nothing is compared"
    elif data["left_pct"] is None:
        end = "and the share left is not defined, because the mean before is 0 or less"
    else:
        end = f"so {_pct(data['left_pct'], 0)} is left"
    return f"{data['signal']}: {told[0]}, {told[1]}, {end}."


def _stretch_table(data: dict) -> str:
    head = ["Stretch", "Years", "Months", "Mean a year", "Spread", "Above 0", "95% range of mean"]
    table = [head]
    named = {label: data["stretches"][key] for key, label in STRETCHES.items()}
    for label, part in (named | {"The last 10 years": data["last_10_years"]}).items():
        if not part["months"]:
            table.append([label, "no month", *[""] * 5])
            continue
        first, last = part["years"]
        around = part["range"]
        table.append(
            [
                label,
                f"{first} to {last}",
                str(part["months"]),
                _pct(part["mean"]),
                _pct(part["spread"]),
                _pct(part["above"], 0),
                NOT_DEFINED if around is None else f"{_pct(around[0])} to {_pct(around[1])}",
            ]
        )
    return text_table(table)


def _left_lines(data: dict, keep: float | None) -> list[str]:
    """The mean before publication at a few shares, with the share really left under them."""
    before, after = data["before"], data["after"]
    if not (before["months"] and after["months"]):
        return []
    shares = sorted({*SHARES, *([] if keep is None else [keep])}, reverse=True)
    table = [[f"{share * 100:g}%", _pct(before["mean"] * share)] for share in shares]
    table.append([f"Really left: {_pct(data['left_pct'], 0)}", _pct(after["mean"])])
    return ["If this much is left of the mean before publication, a year:", text_table(table)]


def _render(data: dict, record: Record, keep: float | None) -> str:
    source, (start, end), missing = record.source, data["sample"], data["missing"]
    holes = "No month is missing between its first and its last month."
    if missing:
        are = "month is" if missing == 1 else "months are"
        holes = f"{missing} {are} missing between its first and its last month; none is filled."
    decades = ", ".join(f"{ten} {_pct(part['mean'])}" for ten, part in data["decades"].items())
    return "\n".join(
        [
            _first_line(data),
            f"{record.idea}. Paper: {source.authors} ({source.year}, {source.venue}); its own "
            f"years are {start} to {end}. {FLATTERS}",
            _stretch_table(data),
            "Range: the mean plus or minus 1.96 times its Newey-West error with 6 lags.",
            f"Mean a year by decade: {decades}.",
            holes,
            *_left_lines(data, keep),
            SCALE,
            "Long-short: it buys one end of all US stocks and sells the other short. Before costs. "
            "Rebuilt from today's version of the history, first known here on "
            f"{data['known_from']}. A retail account cannot hold it. It is background, never a "
            "signal inside a test.",
            f"Data: Chen and Zimmermann, Open Source Asset Pricing, release {data['release']}.",
            data["recorded"],
        ]
    )


# --- the record of the look ------------------------------------------------------------------


def _record(data: dict, rows: pd.DataFrame) -> str:
    """Write the look's one row and say so; a ledger that fails never withholds the text."""
    # `keep` is not part of the look: it reads the same months again.
    look = hashlib.sha256(f"{KIND}|{data['signal']}|{data['published_year']}|".encode())
    look.update(f"{data['sample']}".encode())
    look.update(rows["day"].to_numpy(dtype="datetime64[s]").tobytes())
    look.update(rows["return"].to_numpy(dtype=np.float64).tobytes())
    symbol = f"PUBLISHED:{data['signal']}"
    row = {
        "source": KIND,
        "kind": KIND,
        "engine": ENGINE_NAME,
        "engine_version": ENGINE_VERSION,
        "symbol": symbol,
        "timeframe": "1mo",
        "market": f"{symbol}|1mo",
        "bars_from": int(rows["day"].iloc[0].timestamp()),
        "bars_to": int(rows["day"].iloc[-1].timestamp()),
        "bar_count": len(rows),
        "options": {"release": data["release"]},
        "costs": {"on": False, "pct": 0.0, "from": KIND},
        "variants": 1,
        "variant_sharpes": [],
        "labels": ["costs-off"],
        "error": None,
        "look_key": look.hexdigest(),
    }
    try:
        return f"Recorded as run {append_row(row)['run_index']}."
    except LedgerError as error:
        return f"NOT RECORDED: this look is not in the run ledger. {str(error)[:300]}"


def published(name: str, keep: float | None = None) -> PublishedReturns:
    """The returns of the published effect `name` before and after publication.

    `name` is a signal such as Mom12m, a plain name such as momentum, or words of the record.
    `keep` adds one share, such as 0.6, to the table of what is left.
    """
    if keep is not None and not 0 <= keep <= 1:
        return PublishedReturns("keep is a share from 0 to 1, such as 0.6.", {})
    try:
        release, table = _read_newest()
    except LocalDataError as error:
        return PublishedReturns(str(error), {})
    record = _find(name)
    if isinstance(record, str):
        return PublishedReturns(record, {})
    facts = record.imported
    own = table[table["signal"] == facts.source_id].dropna(subset=["long_short_return"])
    if own.empty:
        sentence = f"The file of release {release} holds no month of {facts.source_id}."
        return PublishedReturns(sentence, {})
    day = pd.to_datetime(own["month"])
    rows = pd.DataFrame(
        {
            "day": day,
            "month": day.dt.to_period("M"),
            "year": day.dt.year,
            "return": own["long_short_return"],
        }
    ).sort_values("day", ignore_index=True)
    data = {
        "signal": facts.source_id,
        "release": release,
        "known_from": f"{pd.to_datetime(own['known_from']).max():%Y-%m-%d}",
        **_measure(
            rows, int(own["published_year"].iloc[0]), (facts.sample_start, facts.sample_end)
        ),
    }
    data["recorded"] = _record(data, rows)
    return PublishedReturns(_render(data, record, keep), data)
