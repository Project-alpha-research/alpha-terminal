"""What happened after insiders bought a stock, for one stock and for all stocks of the library.

For the question "What happens after insiders buy a stock?". Directors, officers and holders of
more than 10% report a trade on Form 4, mostly within two business days. Lakonishok and Lee 2001,
"Are Insider Trades Informative?" (Review of Financial Studies 14), find that prices rise after
purchases by insiders, and find it in small companies; the library holds large ones. See also the
record `insider-purchases` of the idea library.

A purchase counts from the moment its form was public, never from the day of the trade. The SEC's
list does not say which form is a purchase, so each form is opened once and kept. That takes hours
for a whole library, so an answer says which part it covers, and a company counts in the pooled
figures only when all its forms were read: half a company would make its purchases look rarer.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from time import monotonic

import pandas as pd

from alpha_terminal.company.accepted import Read, _count, time_lines
from alpha_terminal.company.filings import Filings, load_filings, match_bars
from alpha_terminal.company.form4 import Purchases, clusters, purchases
from alpha_terminal.company.many import filings_of
from alpha_terminal.company.moments import spaced
from alpha_terminal.company.sec import CompanyError, SecClient, SecUnavailable
from alpha_terminal.engine.costs import cost_pct
from alpha_terminal.engine.repeats import settings_key
from alpha_terminal.engine.state import call
from alpha_terminal.owner_settings import SEC_CONTACT_MISSING, has_sec_contact
from alpha_terminal.research.bars_store import index
from alpha_terminal.setup_lab.controls import CLUSTER_GAP_BARS
from alpha_terminal.setup_lab.many import pool_markets
from alpha_terminal.setup_lab.many_report import (
    BLOCKS_NOTE,
    _fact_lines,
    _horizon_lines,
    library_fault_lines,
)
from alpha_terminal.setup_lab.report import costs_line
from alpha_terminal.setup_lab.scan import EMPTY, SEED, library_look_key
from alpha_terminal.setup_lab.scan_report import skipped_text
from alpha_terminal.setup_lab.study import Rule, SetupLabResult, record
from alpha_terminal.text import MAX_TEXT, fit

EVENTS = {"insiders": "any", "3 insiders": "cluster"}
BUYERS, WITHIN_DAYS = 3, 30
KINDS = {
    "any": "a form with a purchase by an insider",
    "cluster": f"{BUYERS} insiders who bought within {WITHIN_DAYS} days",
}
PUBLIC = "Counted from the day the form was public, not from the day of the purchase."
SOURCE = (
    "Source: Lakonishok and Lee 2001 find the effect in small companies; this library holds large "
    "ones."
)
_NOT_ON_DISK = "This form was not read yet."


class _OnDisk(SecClient):
    """Gives the documents that are on disk and never asks the SEC."""

    def get(self, url: str) -> bytes:
        raise SecUnavailable(_NOT_ON_DISK)


def _read_forms(filings: Filings, client: SecClient, seconds: float) -> Purchases:
    """The forms on disk and, while time is left, those the SEC still has to give."""
    if has_sec_contact():
        return purchases(filings, client, seconds, monotonic)
    try:
        held = purchases(filings, _OnDisk(), math.inf)
    except SecUnavailable:
        raise CompanyError(SEC_CONTACT_MISSING) from None
    if held.left:
        raise CompanyError(SEC_CONTACT_MISSING)
    return held


def moments_of(bought: Purchases, kind: str) -> pd.Series:
    """The moments that count: one for each form with a purchase, or one for each cluster."""
    if kind == "cluster":
        return pd.Series(clusters(bought.table, BUYERS, WITHIN_DAYS), dtype="datetime64[ns, UTC]")
    return bought.table.drop_duplicates("accession")["known_from"].reset_index(drop=True)


def insider_moments(symbol: str, event: str, seconds: float) -> tuple[pd.Series, list[str]]:
    """The moments of `event` in one company's forms, with the sentences that say what was read.

    `CompanyError` holds the whole answer when there is no such moment or nothing is known.
    """
    kind = EVENTS[event]
    client = SecClient()  # one for the list and the forms, so all requests keep their distance
    filings = load_filings(symbol, client)
    bought = _read_forms(filings, client, seconds)
    if bought.forms == bought.others:
        raise CompanyError(
            f"Purchases by insiders of {symbol} are unknown: the SEC's list holds no Form 4 about "
            "its stock. Funds, coins and companies from abroad have no such form."
        )
    if bought.back_to is None:
        raise CompanyError(
            f"The time was used up before one of {_count(bought.forms, 'form')} was read. Ask "
            "again for more."
        )
    covered = _covered(bought)
    if not bought.read:
        looked = _count(bought.forms - bought.left, "form")
        sentence = f"Purchases by insiders of {symbol} are not known yet after {looked}."
        raise CompanyError(" ".join([sentence, *covered]))
    said = f"in {_count(bought.read, 'form')} since {bought.back_to:%Y-%m-%d}"
    moments = moments_of(bought, kind)
    if bought.table.empty:
        raise CompanyError(" ".join([f"No purchase by an insider {said}.", *covered]))
    if moments.empty:
        found = _count(len(bought.table), "purchase")
        sentence = (
            f"{found} by insiders {said}, but never {BUYERS} different people within "
            f"{WITHIN_DAYS} days."
        )
        raise CompanyError(" ".join([sentence, *covered]))
    if kind == "cluster" and bought.left:
        covered.append(f"An event in the first {WITHIN_DAYS} days of this part can be missing.")
    return moments, [PUBLIC, *_who(bought.table), *covered]


def _covered(bought: Purchases) -> list[str]:
    lines = []
    if bought.left:
        lines.append(
            f"Forms read back to {bought.back_to:%Y-%m-%d}. Ask again for the older ones "
            f"({_count(bought.left, 'form')})."
        )
    if bought.why:
        lines.append(bought.why)
    return [*lines, *_not_used([bought])]


def _not_used(read: Collection[Purchases]) -> list[str]:
    """The forms that are not in the figures and why, and the forms without a time."""
    others, broken = sum(b.others for b in read), sum(b.broken for b in read)
    lines = []
    if others:
        verb = "tells" if others == 1 else "tell"
        lines.append(
            f"{_count(others, 'form')} left out: the SEC lists what a company files itself too, "
            f"and {'it' if others == 1 else 'they'} {verb} of the stock of another company."
        )
    if broken:
        lines.append(f"{_count(broken, 'form')} could not be read.")
    return [*lines, *time_lines(Read(0, sum(b.untimed for b in read)), "form")]


def _who(table: pd.DataFrame) -> list[str]:
    forms = table.drop_duplicates("accession")
    planned, large = int(forms["planned"].sum()), int(forms["role"].eq("10% owner").sum())
    if not planned and not large:
        return []
    return [
        f"Of these forms, {planned} under a plan made earlier (marked since April 2023 only) and "
        f"{large} of a 10% owner, which is often a fund; both stay in."
    ]


def insider_buys(
    kind: str = "cluster",
    horizons: Sequence[int] = (20, 60),
    seconds: float = 500,
    *,
    commission_pct: float | None = None,
) -> SetupLabResult:
    """What the stocks of the library did after insiders bought, beside random dates.

    For the question "What happens after insiders buy a stock?".
    `kind` is "cluster" (3 insiders within 30 days) or "any". `seconds` limits the reading from the
    SEC, so give `run_python` a timeout of 600. Each call goes on where the last one stopped.
    """
    horizons = tuple(dict.fromkeys(horizons))
    if kind not in KINDS:
        return _no_figures(['kind must be "cluster" or "any".'])
    if not horizons or any(h < 1 for h in horizons):
        return _no_figures(["horizons must be one or more numbers of 1 or more."])
    library = index()
    held = [row for row in library if row.get("asset_class") == "stock"]
    if not held:
        return _no_figures([EMPTY if not library else "The bars library holds no stocks."])
    complete, reading = _complete([row["symbol"] for row in held], seconds)
    if not complete:
        return _no_figures(reading)
    moments = {symbol: moments_of(bought, kind) for symbol, bought in complete.items()}
    counts = _counts(complete, moments)
    if not any(len(found) for found in moments.values()):
        forms = _count(sum(b.read for b in complete.values()), "form")
        return _no_figures(
            [*reading, f"No such event in their {forms}, so there are no figures.", *counts]
        )
    with call("setup_many") as state:
        pct, source = cost_pct({"commission_pct": commission_pct})
    rows = [row for row in held if row["symbol"] in complete]
    data = pool_markets(rows, _rule_for(moments), warmup=0, horizons=horizons, pct=pct)
    if not data["markets"]:
        return _no_figures([*reading, "Their bars could not be read, so there are no figures."])
    # The rules hold dates only: there is nothing in them to rerun, and the settings name them.
    del data["lookahead"], data["answers"]
    key = library_look_key("insider_buys", [kind, list(horizons), pct], data.pop("looks"))
    data |= {
        "symbol": "library",
        "warmup": 0,
        "seed": SEED,
        "commission_pct": pct,
        "commission_from": source,
        "horizons": data["groups"]["stock"]["horizons"],
        "last_day": max(row["last"] for row in rows),
        "tries": data["markets"] * len(horizons),
        "notes": list(state.notes),
    }
    options = {"group": "stock", "name": f"insiders, {kind}", "horizons": list(horizons)}
    same = settings_key("insider_buys", kind=kind, horizons=horizons, commission_pct=pct)
    record("setup_many", data, data["tries"], options, key, settings_key=same)
    return SetupLabResult(_text(data, kind, reading, counts), data)


def _no_figures(lines: Sequence[str]) -> SetupLabResult:
    return SetupLabResult("\n".join(lines), {"markets": 0, "horizons": {}, "per_market": []})


def _rule_for(moments: dict[str, pd.Series]):
    def rule_for(symbol: str) -> Rule:
        def rule(df: pd.DataFrame) -> pd.Series:
            found = match_bars(df["ts"].to_numpy(), moments[symbol])
            # Spaced here as for one stock: weekly purchases would otherwise join into one event.
            return pd.Series(df.index.isin(spaced(found[found >= 0])), index=df.index)

        return rule

    return rule_for


def _complete(symbols: list[str], seconds: float) -> tuple[dict[str, Purchases], list[str]]:
    """The companies with all forms read, and the lines that say how far the reading is.

    What is on disk is looked at first and needs no time from `seconds`. A server that refuses ends
    the asking, because the next request would end the same way.
    """
    started = monotonic()
    disk, client = _OnDisk(), SecClient()
    found, unknown, left = filings_of(symbols, seconds, client)
    why, asks = left.why, not left.why
    complete: dict[str, Purchases] = {}
    without = len(unknown)
    for symbol in symbols:
        if symbol not in found:
            continue
        bought = _on_disk(found[symbol], disk)
        if bought is None and asks and (rest := seconds - (monotonic() - started)) > 0:
            if not has_sec_contact():
                why, asks = SEC_CONTACT_MISSING, False
                continue
            try:
                bought = purchases(found[symbol], client, rest, monotonic)
            except CompanyError as error:
                why, asks = str(error), False
                continue
            if bought.why:
                why, asks = bought.why, False
        if bought is None or bought.left:
            continue
        if bought.read:
            complete[symbol] = bought
        else:
            without += 1
    line = f"{len(complete)} of {len(symbols)} companies are complete."
    if without:
        line += f" {without} {'is' if without == 1 else 'are'} unknown."
    if len(complete) + without < len(symbols):
        line += " Ask again for more."
    return complete, [line, *([why] if why else [])]


def _on_disk(filings: Filings, disk: SecClient) -> Purchases | None:
    """The purchases when every form is on disk, else None."""
    try:
        bought = purchases(filings, disk, math.inf)
    except SecUnavailable:
        return None
    return None if bought.left else bought


def _counts(complete: dict[str, Purchases], moments: dict[str, pd.Series]) -> list[str]:
    tables = [bought.table.drop_duplicates("accession") for bought in complete.values()]
    bought = sum(len(table) for table in tables)
    without = sum(table.empty for table in tables)
    companies = f"{without} {'company' if without == 1 else 'companies'} without any"
    line = (
        f"{_count(bought, 'form')} with a purchase; {companies}. "
        f"{_count(sum(len(m) for m in moments.values()), 'event')}. A large company has many "
        "grants and few purchases."
    )
    return [line, *_not_used(complete.values())]


def _text(data: dict, kind: str, reading: Sequence[str], counts: Sequence[str]) -> str:
    """The whole text; when it is too long, first without the names, then without the last rows."""
    head = [
        *reading,
        "Companies are read in the library's order, by symbol, so a first answer covers a part of "
        "the list and not a random one.",
        f"The event is {KINDS[kind]}. {PUBLIC}",
        *counts,
        f"The figures use {sum(len(m['match_bars']) for m in data['per_market'])} of these events; "
        f"the others lie outside the bars or within {CLUSTER_GAP_BARS} bars of the last one used.",
        "random = mean of random dates of the same stocks; diff = mean less random, with its 95% "
        "range; above = share of these stocks above their own random dates, about half by luck.",
    ]
    rows = ["\n".join(_horizon_lines(h, row, True)) for h, row in data["horizons"].items()]
    full = "\n".join([*head, *rows, *_tail(data, True)])
    if len(full) < MAX_TEXT:
        return full
    return fit(head, rows, _tail(data, False), left_out=_rows_left_out)


def _rows_left_out(count: int) -> str:
    return f"{count} more horizons are left out; they are in .data." if count else ""


def _tail(data: dict, with_names: bool) -> list[str]:
    skipped = skipped_text(data)
    tries = "1 try" if data["tries"] == 1 else f"{data['tries']} tries"
    run = data["run_id"]
    recorded = data["repeat"].counted(run, f"Recorded as run {run}, {tries}.") if run else ""
    return [
        *_fact_lines(data["groups"]),
        BLOCKS_NOTE,
        *([] if skipped == "none" else [f"Skipped: {skipped}."]),
        *library_fault_lines(data, with_names),
        costs_line(data["commission_pct"], data["commission_from"]),
        SOURCE,
        f"Library's last day: {data['last_day']}. UTC days; stock lists hold survivors only.",
        *data["notes"],
        *([recorded] if recorded else []),
    ]
