"""The markets the bars library holds: the Home list, then the most traded US stocks.

Why it is built this way: every market costs one call of one shared rate budget, so the list is
cut at a size a nightly job can read. The stocks are chosen from today's screener, which costs one
call and needs no list file to keep up to date. Price and 20-day volume only choose names; no
calculation reads them.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from alpha_terminal.home.universe import Market
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

RESEARCH_STOCKS = 300
# The floor the movers widget uses.
MIN_PRICE = 5
US_EXCHANGES = ("NASDAQ", "NYSE", "AMEX", "CBOE")
UNIVERSE_NOTE = (
    "The research list is today's names (survivors only), "
    "chosen with today's 20-day average volume."
)


def screener_answer(api: TerminalApi) -> tuple[dict, list[str]]:
    """Today's screener, or an empty answer and a sentence when the terminal refused it."""
    # No wait on the pacer: it is full of the Home calls, and one call is within the plan.
    try:
        return api.get("/api/screener", {"provider": "lse"}), []
    except TerminalApiError as error:
        if error.status is None:
            raise
        return {}, [
            f"The screener gave no list ({error}), so the research list is the Home list only."
        ]


def research_markets(
    api: TerminalApi, home: Sequence[Market], answer: dict | None = None
) -> tuple[list[Market], list[str]]:
    """The markets to keep, and a sentence when the screener gave no list.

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
    known = {market.symbol for market in home}
    picked = [symbol for _, symbol in sorted(traded)[:RESEARCH_STOCKS]]
    return [*home, *(Market(s, "stock") for s in picked if s not in known)], notes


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
