"""The numbers in a company's reports, each with the day on which it was filed.

Why it is built this way: the SEC keeps every figure of every report (`companyfacts`), also the
first version of a figure that was corrected later. A test must see the version of its own day, so
all versions are kept with their filing day and nothing is overwritten.

The day alone does not say when a report was shown. One that the SEC took after 17:30 New York time
is shown on the next business morning, and the SEC can still set its filing day back to the day
before. So a figure counts from the US business morning after its filing day (`known_days`):
mostly one trading day late. It is too early only when the SEC set the filing day back by more than
one business day, which cannot be seen here; that needs the time of each report.

Only US dollars and the US accounting tags are read. A company that reports in another money or by
other rules has unknown numbers here, never converted ones.
"""

from __future__ import annotations

import io
import json
from datetime import UTC, datetime, timedelta

import pandas as pd

from alpha_terminal.company.filings import next_business_day
from alpha_terminal.company.sec import (
    FOLDER,
    CompanyError,
    SecClient,
    SecEmpty,
    SecNotFound,
    cik_of,
    unknown,
)
from alpha_terminal.files import write_whole
from alpha_terminal.paths import state_dir

FACTS = "https://data.sec.gov/api/xbrl/companyfacts/"
FRESH = timedelta(days=7)
FORMS = frozenset(f + a for f in ("10-K", "10-Q", "20-F", "40-F") for a in ("", "/A"))
# Our name, then the tags that can hold it: the first one that has a period wins there. Companies
# changed their revenue tag around 2018, so one tag alone breaks the history.
TAGS: dict[str, tuple[str, ...]] = {
    "revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "SalesRevenueGoodsNet",
    ),
    "income": ("NetIncomeLoss", "ProfitLoss"),
    "cash_flow": (
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ),
    "gross_profit": ("GrossProfit",),
    "cost": ("CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"),
    "assets": ("Assets",),
    "equity": (
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ),
    "current_assets": ("AssetsCurrent",),
    "current_debts": ("LiabilitiesCurrent",),
    "long_debt": ("LongTermDebtNoncurrent", "LongTermDebt"),
    "shares": (
        "WeightedAverageNumberOfDilutedSharesOutstanding",
        "WeightedAverageNumberOfSharesOutstandingBasic",
    ),
}
# The count of shares on a report's first page. It only tells a split from a correction.
COVER = "cover"
COVER_TAG = "EntityCommonStockSharesOutstanding"
COLUMNS = ["name", "order", "start", "end", "value", "filed", "form"]
_KEY = ["name", "order", "start", "end", "filed", "form"]


def rows_of(body: dict) -> pd.DataFrame:
    """The figures ALPHA uses, one row for each period, tag and filing. A date is text."""
    held = body.get("facts")
    held = held if isinstance(held, dict) else {}
    rows = []
    for name, tags in (*TAGS.items(), (COVER, (COVER_TAG,))):
        part = held.get("dei" if name == COVER else "us-gaap") or {}
        for order, tag in enumerate(tags):
            units = (part.get(tag) or {}).get("units") or {}
            for fact in units.get("shares" if name in ("shares", COVER) else "USD") or []:
                value = fact.get("val")
                usable = isinstance(value, int | float) and fact.get("end") and fact.get("filed")
                if usable and fact.get("form") in FORMS:
                    when = (fact.get("start") or "", fact["end"])
                    rows.append((name, order, *when, float(value), fact["filed"], fact["form"]))
    table = pd.DataFrame(rows, columns=COLUMNS)
    # The same figure is listed again for each calendar frame it belongs to.
    return table.drop_duplicates(_KEY, keep="last").sort_values(_KEY, ignore_index=True)


def known_days(filed: pd.Series) -> pd.Series:
    """The first US business day after each filing day; the figures count from its morning on."""
    day_after = pd.to_datetime(filed, format="%Y-%m-%d") + pd.Timedelta(days=1)
    days = next_business_day(day_after.to_numpy(dtype="datetime64[D]"))
    return pd.Series(days, index=filed.index, dtype="datetime64[s]")


def load_facts(
    symbol: str,
    client: SecClient | None = None,
    now: datetime | None = None,
    fresh: timedelta = FRESH,
) -> pd.DataFrame:
    """All versions of the figures of `symbol`; asked again when the copy is older than `fresh`.

    An empty answer is never kept: the older copy is used, and the next question asks again.
    `attrs` holds the company's `name` and the day the copy was read.
    """
    client, now = client or SecClient(), now or datetime.now(UTC)
    try:
        cik, company = cik_of(symbol, client)
        body, folder = {}, state_dir() / FOLDER / cik
        table, read_at = _held(folder)
        if table is None or now - read_at > fresh:
            body = _asked(symbol, cik, client, has_copy=table is not None)
    except CompanyError as error:
        raise unknown(error, f"the numbers of {symbol}") from None
    if body:
        told = rows_of(body)
        # The copy on disk comes first, so a figure once read is never replaced.
        parts = [part for part in (table, told) if part is not None and len(part)]
        table = pd.concat(parts, ignore_index=True) if parts else told
        table = table.drop_duplicates(_KEY, keep="first").sort_values(_KEY, ignore_index=True)
        buffer = io.BytesIO()
        table.to_parquet(buffer, index=False)
        write_whole(folder / "facts.parquet", buffer.getvalue())
        about = json.dumps({"read_at": now.isoformat()}).encode()
        write_whole(folder / "facts.json", about)
        read_at = now
    if not _has_figures(table):
        raise CompanyError(
            f"{symbol} files no figures in US dollars under US accounting rules, "
            "so its numbers are unknown here."
        )
    return _named(table, company, read_at)


def facts_on_disk(symbol: str, fresh: timedelta, now: datetime) -> pd.DataFrame | None:
    """The same from a copy not older than `fresh`, without asking the SEC; else None."""
    try:
        cik, company = cik_of(symbol, None)
    except CompanyError:
        return None
    table, read_at = _held(state_dir() / FOLDER / cik)
    if now - read_at > fresh or not _has_figures(table):
        return None
    return _named(table, company, read_at)


def _has_figures(table: pd.DataFrame | None) -> bool:
    return table is not None and not table["name"].eq(COVER).all()


def _named(table: pd.DataFrame, company: str, read_at: datetime) -> pd.DataFrame:
    table.attrs.update(company=company, read_on=read_at.date().isoformat())
    return table


def _asked(symbol: str, cik: str, client: SecClient, *, has_copy: bool) -> dict:
    """The SEC's answer, or {} when no figure is in it."""
    try:
        body = client.json(f"{FACTS}CIK{cik}.json")
    except SecEmpty as error:
        if has_copy:
            return {}
        if isinstance(error, SecNotFound):
            raise SecNotFound(
                f"The SEC holds no figures for {symbol}, so its numbers are unknown. "
                "A fund has none."
            ) from None
        raise
    held = body.get("facts")
    return body if isinstance(held, dict) and any(held.values()) else {}


def _held(folder) -> tuple[pd.DataFrame | None, datetime]:
    never = datetime.min.replace(tzinfo=UTC)
    try:
        table = pd.read_parquet(folder / "facts.parquet")
        read_at = datetime.fromisoformat(
            json.loads((folder / "facts.json").read_bytes())["read_at"]
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None, never
    return (table, read_at) if list(table.columns) == COLUMNS else (None, never)
