"""The lines RUN prints under a backtest: future prices, costs and the number of the run.

Why it is built this way: the report in their terminal knows only its own figures, so a rule that
reads the future looks like a great one there. The words are made here and our page script only
prints them, so that each figure has one source. They travel in the `alpha` part of the answer and
not in `stats`: a list is no reading, and there it would reach the assistant's answer.
"""

from __future__ import annotations

from collections.abc import Mapping


def run_lines(stats: Mapping) -> list[dict]:
    """The lines as `{text, warn}`, from the readings of one finished run."""
    lines = []

    def say(text: str, warn: bool = False) -> None:
        lines.append({"text": text, "warn": warn})

    flags, checked = stats.get("alphaLookaheadFlags", 0), stats.get("alphaLookaheadChecked", 0)
    if flags:
        say(
            f"This rule may use future prices: {flags} of {checked} checks changed when later bars "
            "were changed. A stop or limit order inside the bar can also cause this. "
            "Do not trust these figures before the script is checked.",
            warn=True,
        )
    elif stats.get("alphaBestPriceFlag"):
        say(
            f"This rule probably uses future prices: {stats['alphaBestPriceFills']} fills are at "
            "the best price of their bar. Do not trust these figures.",
            warn=True,
        )
    elif not checked:
        say("Not checked for future prices.")
    if not stats["alphaCostsOn"]:
        say("Costs are off: not after costs.")
    elif stats["alphaCostFrom"] == "default":
        say(f"Costs: {stats['alphaCostPct']:.2f}% a side, the default.")
    else:
        say(f"Costs: {stats['alphaCostPct']:g}% a side, as sent.")
    if run := stats["alphaRunId"]:
        say(f"Recorded as run {run}. Ask the assistant what its figures mean.")
    else:
        say("Not recorded.", warn=True)
    return lines
