"""The kind and the market of a ledger row, in the words the owner reads.

They stand in the engine and not in the reports, because the engine's own table of runs says them
too, and the engine imports nothing that stands above it.
"""

from __future__ import annotations

from collections.abc import Mapping

# A kind needs an entry only when the rule of `kind_words` does not give its words.
KIND_WORDS = {
    "run": "Backtest",
    "montecarlo": "Monte Carlo",
    "walkforward": "Walk-forward",
    "panel": "Many markets at once",
    "setup_lab": "Setup Lab",
    "setup_scan": "Setup scan",
    "setup_compare": "Setup beside comparisons",
    "setup_many": "Setup on many markets",
    "stress": "Harder look",
    "when_it_works": "When it works",
    "look": "Closer look",
    "setup_trade": "Setup trade",
    "event_days": "Event days",
    "take_apart": "Rule taken apart",
    "eye_test": "Eye test",
    "candle_table": "Candle table",
    "lookalike": "Lookalike",
    "unusual": "Unusual now",
    "market_study": "Market study",
    "night_day": "Night and day",
    "mix": "Mix of ideas",
    "grow": "Savings plan",
    "mine_shapes": "Mined shapes",
}


def market_parts(row: Mapping) -> tuple[str, str]:
    """The symbol and the timeframe of a row, read from `market` and never from `timeframe`,
    which is empty for Monte Carlo and walk-forward rows."""
    symbol, _, frame = str(row.get("market") or "").partition("|")
    return symbol or "UNKNOWN", frame


def kind_words(kind: object) -> str:
    """A kind as the owner reads it: `rank_account` is "Rank account"."""
    return KIND_WORDS.get(kind) or str(kind).replace("_", " ").capitalize()
