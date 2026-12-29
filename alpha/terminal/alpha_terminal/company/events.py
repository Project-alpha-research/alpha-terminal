"""Events that only a company's own filings tell, for `event_days(symbol, "earnings")`.

For the questions "What does NVDA do after its earnings?" and "What happens after insiders buy a
stock?" (`insiders`, or `3 insiders` for 3 people within 30 days, see `insiders.py`). Nobody knows
the exact time of a filing long before, so unlike a Fed day the study begins after it: the moment
is the one from which the SEC showed it (`known_from`), and the entry is the first daily open after
that. An answer without such filings gives its reason; it holds no figures and writes no ledger row.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from alpha_terminal.company.accepted import time_lines
from alpha_terminal.company.filings import Filings, is_earnings, load_filings, read_times
from alpha_terminal.company.insiders import EVENTS as INSIDER_EVENTS
from alpha_terminal.company.insiders import insider_moments
from alpha_terminal.company.moments import after_moments
from alpha_terminal.company.sec import CompanyError, SecClient
from alpha_terminal.setup_lab.load import read_bars
from alpha_terminal.setup_lab.study import SetupLabResult
from alpha_terminal.terminal_api import TerminalApi

ENTRY = "The entry is the first daily open after the SEC showed the report."
NO_MOVE = "The size of the move is left out: it needs the time of every report."
SECONDS = 90  # for the times of the reports; about 45 since 2016, about 3 a second
INSIDER_FOUND = {
    "any": "Forms with a purchase by an insider",
    "cluster": "Times 3 insiders had bought within 30 days",
}


def is_company_event(event: str) -> bool:
    """Whether `event_days` finds this event in a company's filings and not in the calendar."""
    return _name(event) in ("earnings", *INSIDER_EVENTS)


def _name(event: str) -> str:
    return " ".join(str(event or "").lower().split())


def earnings_of(symbol: str) -> tuple[Filings, pd.DataFrame, list[str]]:
    """The company's filings, its earnings reports, and what to say when a time is not there.

    `CompanyError` holds the reason when there is no report.
    """
    client = SecClient()  # one for the list and the times, so all requests keep their distance
    found = load_filings(symbol, client)
    if not is_earnings(found.table).any():
        raise CompanyError(
            f"Earnings reports of {symbol} are unknown: the SEC's list holds no 8-K with item "
            "2.02 for it. A fund or a coin has no such report, and a company from abroad uses "
            "form 6-K."
        )
    found, read = read_times(found, is_earnings(found.table), client, SECONDS)
    return found, found.table[is_earnings(found.table)], time_lines(read, "report")


def company_event_days(
    symbol: str,
    event: str = "earnings",
    *,
    commission_pct: float | None = None,
    seed: int = 7,
    my_data: bool = False,
    api: TerminalApi | None = None,
    now: datetime | None = None,
    seconds: float = 400,
) -> SetupLabResult:
    """What `symbol` did after its own earnings reports or insider purchases, beside random dates.

    `seconds` limits the reading of Form 4s: a company can have over 1,000, about 3 a second.
    """
    if not is_company_event(event):
        raise ValueError(f"{event!r} is not an event of a company's filings.")
    event = _name(event)
    study = {"event": event, "commission_pct": commission_pct, "seed": seed}
    try:
        if event in INSIDER_EVENTS:
            moments, lines = insider_moments(symbol, event, seconds)
            study["found"] = INSIDER_FOUND[INSIDER_EVENTS[event]]
        else:
            _, reports, times = earnings_of(symbol)
            moments, lines = reports["known_from"], [ENTRY, *times, *([NO_MOVE] if times else [])]
            study["found"] = "Earnings reports found"
            study["accepted"] = None if times else reports["accepted_at"]
    except CompanyError as error:
        return SetupLabResult(str(error), {"symbol": symbol, "events": [], "horizons": {}})
    file_call = f'event_days("{symbol}", "{event}", my_data=True)'
    bars = read_bars(symbol, my_data=my_data, api=api, now=now, call=file_call)
    return after_moments(symbol, bars, moments, lines=lines, **study)
