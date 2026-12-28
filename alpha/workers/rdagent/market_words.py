"""What RD-Agent is told about who is in the panel; no RD-Agent is imported, so a test reads it."""

from __future__ import annotations

COINS = "crypto-wide"  # `alpha_terminal.research.panel_report.WIDE`, in the other environment


def market_words(asset_class: str) -> str:
    if asset_class == COINS:
        return (
            "The table also holds coins that died or left the exchange; a coin that ends inside a "
            "holding time is sold at its last close. Trading never stops, also not at weekends."
        )
    return "Stock lists hold survivors only."
