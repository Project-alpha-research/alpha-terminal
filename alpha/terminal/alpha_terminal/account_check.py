"""A second opinion on a small account: vectorbt books the same trades beside our own booking.

Example prompt: "Check the small account of run 12 with 5,000 dollars and a smallest fee of 1."

Why it is built this way: whole shares and a smallest fee are booked by code of our own
(`engine/small_account.py`), because the engine's accounting knows neither. A slip there would show
in no other number. vectorbt is a well-tested package that stands in the lab, so it gets the same
trades, with the share of the account that the run gave each of them, and works out the shares, the
fees and the cash by itself. The two are shown side by side; when they differ, the first trade that
does is named. It chooses nothing, so it is one look in the ledger and no try.
"""

from __future__ import annotations

import copy

from alpha_terminal.engine.accounting import account as book
from alpha_terminal.engine.recorded import (
    Reading,
    RecordedError,
    load_run,
    raw_trades,
    record_look,
)
from alpha_terminal.engine.small_account import INCOME, Terms, shares_of_account, small_account
from alpha_terminal.engine.state import call
from alpha_terminal.lab import LabError, run_lab
from alpha_terminal.text import table

SECONDS = 180  # the first call compiles vectorbt
CENT = 0.01
OVERLAP = (
    "The trades of run {run} overlap, and vectorbt cannot size a trade by the closed equity while "
    "another one is open. Choose a run that holds one position at a time."
)
NOT_CHECKED = (
    "Both get the trades, their prices and their share of the account from the run, so a mistake "
    "in the run itself shows in both. Interest, currency and tax are not part of this check."
)


def check_account(
    run: int, account: float, *, fee_per_share: float | None = None, min_fee: float = 0.0
) -> Reading:
    """The trades of run `run` on `account`, booked by ALPHA and by vectorbt."""
    terms = Terms(0.0 if account is None else account, fee_per_share, min_fee)
    if problem := terms.problem():
        return Reading(problem, {})
    try:
        rec = load_run(run)
        trades, bars = raw_trades(rec)
    except RecordedError as error:
        return Reading(str(error), {})
    if not trades:
        return Reading(f"Run {run} made no trades, so there is nothing to book.", {})
    symbol, pct = rec.market[0], rec.cost_pct
    with call("look"):
        ours = small_account(trades, bars, capital=rec.capital, pct=pct, symbol=symbol, terms=terms)
        if ours["overlap"]:
            return Reading(OVERLAP.format(run=run), {})
        booked = [copy.copy(trade) for trade in trades]
        book(booked, bars.drop(columns=[n for n in INCOME if n in bars]), rec.capital, pct / 100)
        shares = shares_of_account(booked, rec.capital)[0]
    order = sorted(range(len(booked)), key=lambda k: (booked[k]._entry_i, booked[k]._exit_i))
    asked = {
        "entry": [booked[k].entry_price for k in order],
        "exit": [booked[k].exit_price for k in order],
        "side": [1 if booked[k].direction == "long" else -1 for k in order],
        "share": [shares[k] for k in order],
        "account": float(account),
        "pct": pct,
        "per_share": fee_per_share,
        "min_fee": float(min_fee),
        "whole": ours["whole"],
    }
    try:
        theirs = run_lab("small_account_check", asked, SECONDS)
    except LabError as error:
        return Reading(str(error), {})
    recorded = record_look(rec.row, "account_check", terms.typed())
    apart = _apart(ours, theirs)
    lines = [rec.headline(), _side_by_side(ours, theirs), apart, NOT_CHECKED, recorded]
    return Reading("\n".join(lines), {"ours": ours, "theirs": theirs})


def _side_by_side(ours: dict, theirs: dict) -> str:
    rows = [["booked by", "final", "all fees", "trades"]]
    for name, found, count in (
        ("ALPHA", ours, len(ours["made"])),
        ("vectorbt", theirs, len(theirs["shares"])),
    ):
        rows.append([name, f"{found['final']:,.2f}", f"{found['fees']:,.2f}", str(count)])
    return table(rows)


def _apart(ours: dict, theirs: dict) -> str:
    """Where the two bookings part, or that they do not."""
    mine, other = [one["shares"] for one in ours["made"]], theirs["shares"]
    for number, (a, b) in enumerate(zip(mine, other, strict=False), 1):
        if abs(a - b) > 1e-6 * max(1.0, abs(a)):
            return f"They part at filled trade {number}: ALPHA holds {a:g} shares, vectorbt {b:g}."
    if len(mine) != len(other):
        return f"ALPHA fills {len(mine)} trades and vectorbt {len(other)}."
    gap = abs(ours["final"] - theirs["final"])
    if gap < CENT:
        return "Both give the same shares in every trade and the same final amount, to the cent."
    return f"The shares are the same and the final amounts are {gap:,.2f} apart."
