"""The markets the bars library holds: Home, the most traded US stocks, whole other groups, and the
1,000 stocks that come next, as the group `small`.

Why it is built this way: every market costs one call of one shared rate budget, so the list is
cut at a size a nightly job can read. The stocks are chosen from today's screener, which costs one
call and needs no list file to keep up to date. Price and 20-day volume only choose names; no
calculation reads them. The funds are a short list we ship; the coins, currency pairs, futures and
commodities are all that LSE's catalogue holds, which is one more call. The new groups come after
the stocks, so a scan that stops early loses the least. The small stocks come last of all: large
funds cannot trade them in size, so an edge may last longer there, but a daily read of each would
take 40 minutes, so each is read once a week.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

from alpha_terminal.markets.universe import ASSET_CLASSES, DAILY, SMALL, Market, shipped_markets
from alpha_terminal.research.bars_store import listed, rows_or_copy
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

RESEARCH_STOCKS = 300
SMALL_STOCKS = 1000
# The floor the movers widget uses.
MIN_PRICE = 5
US_EXCHANGES = ("NASDAQ", "NYSE", "AMEX", "CBOE")
CATALOGUE_CLASSES = ("crypto", "forex", "futures", "commodity")
# The first two are made to stay at one dollar, so a ranking of coins would hold them by mistake.
# The last two are small copies of two other futures, so each would count twice.
LEFT_OUT = ("USDC/USD", "FDUSD/USD", "MICRONASDAQ100.F", "MICROSP500.F")
UNIVERSE_NOTE = (
    "The research list is Home, the US stocks with the most money traded (today's 20-day average "
    "volume), a fixed list of funds, and LSE's coins, currencies, futures and commodities. "
    f"The next {SMALL_STOCKS:,} stocks by money traded are the group small, read once a week. "
    "It holds today's names; stocks, funds and coins are survivors only."
)


def screener_answer(api: TerminalApi) -> tuple[dict, list[str]]:
    """Today's screener, or an empty answer and a sentence when the terminal refused it."""
    # No wait on the pacer: it is full of the Home calls, and one call is within the plan.
    try:
        return api.get("/api/screener", {"provider": "lse"}), []
    except TerminalApiError as error:
        if error.status is None:
            raise
        return {}, [f"The screener gave no list ({error}), so the stocks are those already held."]


def research_markets(
    api: TerminalApi, home: Sequence[Market], answer: dict | None = None
) -> tuple[list[Market], list[str]]:
    """The markets to keep, and a sentence for each list that LSE did not give.

    `answer` is a screener answer the caller has; without it the screener is asked here.
    """
    notes: list[str] = []
    if answer is None:
        answer, notes = screener_answer(api)
    traded = []
    for row in answer.get("data") or []:
        value = _traded_value(row)
        if value is not None:
            traded.append((-value, row["symbol"]))
    ranked = [symbol for _, symbol in sorted(traded)[: RESEARCH_STOCKS + SMALL_STOCKS]]
    stocks = [Market(symbol, "stock") for symbol in ranked[:RESEARCH_STOCKS]]
    small = [Market(symbol, "stock", SMALL) for symbol in ranked[RESEARCH_STOCKS:]]
    if not ranked:
        # A day without an answer is no news on any market, so none leaves the list for it.
        stocks, small = _held(("stock",)), _held(("stock",), SMALL)
    funds = shipped_markets(Path(__file__).with_name("funds.csv"))
    others, more = _catalogue_markets(api)
    chosen: dict[str, Market] = {}
    for market in [*home, *stocks, *funds, *others, *small]:
        chosen.setdefault(market.symbol, market)
    return list(chosen.values()), [*notes, *more]


def _held(classes: Sequence[str], group: str = DAILY) -> list[Market]:
    """The markets of these classes on the newest list of the library."""
    # A damaged index does not stop the scan here: the refresh comes next and writes it again.
    rows = listed(rows_or_copy()[0], group)
    return [
        Market(row["symbol"], row["asset_class"], group)
        for row in rows
        if row.get("asset_class") in classes
    ]


def _catalogue_markets(api: TerminalApi) -> tuple[list[Market], list[str]]:
    """Every coin, pair, future and commodity of LSE, or those held when it gives no list."""
    reason = "its answer held none"
    try:
        rows = api.get("/api/instruments", {"provider": "lse", "query": "", "all_current": "true"})
    except TerminalApiError as error:
        # No answer at all is a note too: the bars are asked next, and stop when nothing answers.
        rows, reason = [], str(error)
    found = []
    for row in rows:
        symbol = row.get("symbol")
        asset_class = ASSET_CLASSES.get(str(row.get("category", "")).lower())
        if not isinstance(symbol, str) or not symbol or symbol in LEFT_OUT:
            continue
        if asset_class in CATALOGUE_CLASSES:
            found.append(Market(symbol, asset_class))
    if found:
        return found, []
    return _held(CATALOGUE_CLASSES), [
        f"LSE's catalogue gave no coins, currencies, futures or commodities ({reason}); "
        "the ones already held stay on the list."
    ]


def _traded_value(row: dict) -> float | None:
    """Money traded in a day, or None for a row the rule leaves out."""
    symbol = row.get("symbol")
    price, volume = row.get("price"), row.get("avg_volume_20d")
    if row.get("asset_class") != "stock" or row.get("exchange") not in US_EXCHANGES:
        return None
    if not isinstance(symbol, str) or not symbol or not _number(price) or not _number(volume):
        return None
    return price * volume if price >= MIN_PRICE else None


def _number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return not math.isnan(value)
