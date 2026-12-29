"""`known_factors(12)`: how much of run 12 is the market, its sector and momentum, in words.

A prompt that leads here: "Is this just momentum?"

Why it is built this way: a good return can be the market in other clothes. The daily split uses
parts that a retail account could really hold; the monthly one sets the run beside effects as they
were published, which it could not. Both read a finished run and choose nothing, so the look adds no
try. No share and no range decides anything here, and the text says what a slope cannot tell.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from alpha_terminal.engine.clean import DAY_SECONDS
from alpha_terminal.engine.recorded import (
    SURVIVORS,
    Recorded,
    RecordedError,
    load_run,
    record_look,
)
from alpha_terminal.known_factors.parts import (
    EFFECTS,
    MARKET,
    PartError,
    Source,
    common_days,
    library_basket,
    moves,
    one_sided_days,
    onto,
    published_months,
    run_by_day,
    sector_fund,
    source_of,
    tested_name,
    told_source,
    whole_months,
)
from alpha_terminal.known_factors.split import split_until_it_fits
from alpha_terminal.local_data import LocalDataError
from alpha_terminal.setup_lab.load import call_text, file_line
from alpha_terminal.text import Reading, day, table

DAYS, MONTHS = 252, 12
MOMENTUM = "momentum"
MIN_MONTHS = 36
TOO_ALIKE = (
    "A part is left out when it moves too much like the others or when the shared days are too few."
)
INCOME_INSIDE = (
    "the run's returns hold the dividends or interest it was tested with and the parts leave them "
    "out, so that income falls into what is left."
)
OTHER_MOMENTUM = (
    "This table has the published momentum effect in place of our basket, so what is left can "
    "differ from the daily table."
)
OTHER_HOURS = "The run is not on a My Data file; other hours in those files would move the slopes."
BASKET_SURVIVORS = "The momentum basket holds survivors only, so it looks better than life."
MONTHS_BEFORE_COSTS = "The published months are before costs and need short selling."
ALWAYS = (
    "Slopes are averages over the whole time; a strategy that is in the market half of the time "
    "shows half a slope.",
    "What is left can also be luck or a part that is not in this list.",
)


def _points(value: float) -> str:
    # Adding 0 turns a rounded -0.0 into 0.0.
    return f"{round(value * 100, 1) + 0.0:.1f}"


def _share(value: float) -> str:
    return f"{round(value * 100) + 0:d}%"


def _between(low: float, high: float, form: str = "z.2f") -> str:
    return f"({format(low, form)} to {format(high, form)})"


def _table(found: Mapping) -> str:
    """One line a part, then what is left and the run itself; shares only when the run gained."""
    total, gained = found["total"], found["total"] > 0
    low, high = (_points(end) for end in found["range"])
    lines = [["Part", "Slope (95% range)", "Points a year"]]
    lines += [
        [part["name"], f"{part['slope']:z.2f} {_between(*part['range'])}", _points(part["earned"])]
        for part in found["parts"]
    ]
    lines.append(["what is left", "", f"{_points(found['left'])} ({low} to {high})"])
    lines.append(["the run", "", _points(total)])
    if gained:
        amounts = [*(part["earned"] for part in found["parts"]), found["left"], total]
        shares = ["Share", *(_share(amount / total) for amount in amounts)]
        lines = [[*line, share] for line, share in zip(lines, shares, strict=True)]
    return table(lines)


def _share_line(found: Mapping) -> str:
    if found["total"] <= 0:
        return "No share, because the run lost money."
    share = found["parts"][0]["earned"] / found["total"]
    return f"About {_share(share)} of this return is owning the market."


def _source_line(rec: Recorded, source: Source, fund: str) -> str:
    income = {"alphaDividends", "alphaCashInterest"} & set(rec.row.get("readings") or {})
    left_out = INCOME_INSIDE if income else "dividends are left out on both sides."
    own_file = told_source(rec).startswith("My Data file")
    if source.my_data:
        other = "" if own_file else f" {OTHER_HOURS}"
        files = file_line([MARKET, *([fund] if fund else [])])
        return f"The parts are read from My Data files. {files}{other} Close to close; {left_out}"
    if not source.long and own_file:
        return (
            "The run is on a My Data file and the parts are LSE's daily bars; other hours in that "
            f"file would move the slopes. Close to close; {left_out}"
        )
    clock = "LSE's daily bars, extended hours included"
    if source.long:
        clock = "the long files on this computer, session hours alone"
    return f"Prices of both sides: {clock}, close to close; {left_out}"


def _daily_table(
    returns: pd.Series, start: pd.Timestamp, source: Source, name: str, asked: str | None
) -> tuple[pd.DataFrame, list[str], str]:
    """The run and its parts on their shared days, the sentences on them, and the fund used."""
    market = source.closes(MARKET)
    days = common_days(returns, start, market)
    joined = pd.DataFrame({"run": onto(days, returns), MARKET: moves(days, market)})
    # The first shared day only starts a move; what the run did after it is in that move.
    inside = (returns.index > days.min()) & (returns.index <= days.max())
    joined.attrs["outside"] = int((~inside).sum())
    said = []
    if alone := one_sided_days(days, returns, start, market):
        said.append(
            f"Days that only one side traded: {alone}; each is in the next day both traded."
        )
    fund, sentence = sector_fund(name.removesuffix("_LONG"), asked)
    try:
        if fund:
            joined[f"{fund} less {MARKET}"] = moves(days, source.closes(fund)) - joined[MARKET]
    except PartError as error:
        fund, sentence = None, f"Sector part: left out; {error}."
    said.append(sentence)
    if source.my_data:
        said.append("Momentum basket: left out, because the bars library is another source.")
        return joined, said, fund or ""
    if source.long:
        said.append(
            "Momentum basket: left out, because the library covers other years and another clock. "
            "The monthly part below has the published momentum effect."
        )
        return joined, said, fund or ""
    try:
        joined[MOMENTUM] = onto(days, library_basket())
    except PartError as error:
        said.append(f"Momentum basket: left out, because {error}.")
    return joined, said, fund or ""


def _by_day(joined: pd.DataFrame, said: list[str], run: int) -> dict:
    """The daily split and its lines; `RecordedError` with one sentence when there is none."""
    found, gone = split_until_it_fits(joined, DAYS)
    if found is None:
        raise RecordedError(f"Run {run} cannot be split by day: {gone[-1][1]}.")
    rows = found.pop("rows")
    first, last = rows.index[0], rows.index[-1]
    unread = len(joined) - len(rows) + joined.attrs["outside"]
    lines = [
        f"By day, {day(first.timestamp())} to {day(last.timestamp())}: {found['n']:,} shared days.",
        f"Days left out, because a part has no value: {unread}." if unread else "",
        *said,
        *(f"{name}: left out ({reason})." for name, reason in gone),
        TOO_ALIKE if gone else "",
    ]
    text = "\n".join([" ".join(filter(None, lines)), _table(found), _share_line(found)])
    return {"text": text, "split": found, "rows": rows}


def _by_month(returns: pd.Series, start: pd.Timestamp, source: Source) -> tuple[str, dict | None]:
    """The run's whole months against SPY and the published effects."""
    try:
        effects, last = published_months()
    except LocalDataError as error:
        return f"By month: left out. {error}", None
    market = source.closes(MARKET)
    joined = pd.concat(
        {
            "run": whole_months(returns, start),
            MARKET: whole_months(market.pct_change(fill_method=None).iloc[1:], market.index[0]),
            **{name: effects[name] for name in effects},
        },
        axis=1,
    )
    head = f"By month, against published effects (the file ends in {last}):"
    names = [name for name in EFFECTS if name in effects]
    missing = [name for name in EFFECTS if name not in effects]
    lacks = f" Not in the file: {', '.join(missing)}." if missing else ""
    shared = len(joined[["run", MARKET, *names[:1]]].dropna())
    if shared < MIN_MONTHS or not names:
        return (
            f"{head} The run and the published file share {shared} months; this part needs at "
            f"least {MIN_MONTHS}.{lacks}"
        ), None
    found, gone = split_until_it_fits(joined, MONTHS, fewest=2)
    if found is None:
        return f"{head} left out ({gone[-1][1]}).{lacks}", None
    rows = found.pop("rows")
    # The effects go from the end of the list; they are named in the order of the list.
    out = [name for name, _ in reversed(gone)]
    fit = f" Left out to fit: {', '.join(out)} ({gone[0][1]})." if gone else ""
    told = f"{head} {found['n']} whole months, {rows.index[0]} to {rows.index[-1]}.{fit}{lacks}"
    return f"{told}\n{_table(found)}", found


def _opened(run: int) -> Recorded:
    rec = load_run(run)
    times = rec.bars["ts"].to_numpy()
    if len(times) < 2 or float(np.median(np.diff(times))) != DAY_SECONDS:
        raise RecordedError(
            f"Run {run} is not on daily bars, and the parts are read by day. Use a daily run."
        )
    return rec


def _has(found: Mapping | None, name: str) -> bool:
    return found is not None and any(part["name"] == name for part in found["parts"])


def _text(lines: Sequence[str]) -> str:
    return "\n".join(line for line in lines if line)


def known_factors(run: int, *, sector: str | None = None, my_data: bool = False) -> Reading:
    """The return of the recorded daily run `run`, split into parts that anyone can buy.

    `sector="XLK"` names the sector fund by hand and `sector=""` leaves it out; else the stock's own
    sector is looked up. `my_data=True` reads SPY and the fund from the owner's files in My Data.
    One ledger row and no try, because nothing is chosen.
    """
    try:
        rec = _opened(run)
        name = tested_name(rec)
        source = source_of(rec, my_data, call_text(known_factors, run, sector=sector, my_data=True))
        returns, start = run_by_day(rec)
        joined, said, fund = _daily_table(returns, start, source, name, sector)
        daily = _by_day(joined, said, run)
    except RecordedError as error:
        return Reading(str(error), {})
    except PartError as error:
        return Reading(f"Run {run} cannot be split, because {error}.", {})
    settings = {"sector": fund} | ({"my_data": True} if my_data else {})
    monthly, months = _by_month(returns, start, source)
    basket = _has(daily["split"], MOMENTUM)
    cautions = [
        BASKET_SURVIVORS if basket else "",
        MONTHS_BEFORE_COSTS if months else "",
        *ALWAYS,
    ]
    paid = "Its commission is already in these returns. " if rec.cost_pct > 0 else ""
    text = _text(
        [
            rec.headline(),
            f"{paid}{_source_line(rec, source, fund)}",
            daily["text"],
            monthly,
            OTHER_MOMENTUM if basket and _has(months, EFFECTS[0]) else "",
            "Points a year are averages, not compounded.",
            " ".join(filter(None, cautions)),
            SURVIVORS,
            record_look(rec.row, "known_factors", settings),
        ]
    )
    rows = daily["rows"]
    data = {"day": daily["split"], "table": rows, "first": rows.index[0], "last": rows.index[-1]}
    return Reading(text, data | ({"month": months} if months else {}))
