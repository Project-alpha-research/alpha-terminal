"""Earnings reports of the made-up company AAA, on the disk as the company package keeps them."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
from alpha_terminal.company.accepted import FILE
from alpha_terminal.company.filings import COLUMNS


def put_reports(
    state: Path,
    *taken: str,
    covered: str = "2016-01-01",
    read: str = "2026-12-28",
    untimed: Sequence[int] = (),
) -> None:
    """`taken` are UTC moments such as 2026-11-19T21:05:00.000Z, and the list shows them so.

    The page with the time was not read for the reports whose place is in `untimed`.
    """
    folder = state / "company" / "0000000001"
    folder.mkdir(parents=True, exist_ok=True)
    tickers = {"0": {"cik_str": 1, "ticker": "AAA", "title": "Made up"}}
    (state / "company" / "tickers.json").write_text(json.dumps(tickers))
    names = [f"0000000001-26-{number:06d}" for number in range(len(taken))]
    rows = [
        (name, "8-K", day[:10], "", day, "2.02,9.01", "a.htm")
        for name, day in zip(names, taken, strict=True)
    ]
    pd.DataFrame(rows, columns=COLUMNS).to_parquet(folder / "filings.parquet", index=False)
    about = {"covered_from": covered, "read_at": f"{read}T00:00:00+00:00"}
    (folder / "filings.json").write_text(json.dumps(about))
    stamps = {
        name: f"{pd.Timestamp(day).tz_convert('America/New_York'):%Y%m%d%H%M%S}"
        for number, (name, day) in enumerate(zip(names, taken, strict=True))
        if number not in untimed
    }
    (folder / FILE).write_text(json.dumps(stamps))
