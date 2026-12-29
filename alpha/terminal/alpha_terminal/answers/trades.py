"""What the stored trades of a run say: how many won, the average win, the longest losing streak.

Why it is built this way: `run_backtest` prints these figures and the ledger row does not hold them,
so an honest answer looked invented. They are worked out from the trades kept with the run, by the
function that made the printed ones, so they are also right for a run of long ago.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from alpha_terminal.answers.facts import Fact
from alpha_terminal.engine.run_store import RunStoreError, load_result
from alpha_terminal.engine.stats import profit_stats

# The printed figure: its topic, its plain label, its unit.
_FIGURES = {
    "winningTrades": ("winners", "Number of winning trades", "number"),
    "losingTrades": ("losers", "Number of losing trades", "number"),
    "winRate": ("winrate", "Winning trades, percent of all trades", "percent"),
    "avgTrade": ("avgtrade", "Average profit of a trade", "number"),
    "avgWin": ("avgwin", "Average win", "number"),
    "avgLoss": ("avgloss", "Average loss", "number"),
    "largestWin": ("maxwin", "Largest win", "number"),
    "largestLoss": ("maxloss", "Largest loss", "number"),
    "maxConsecWins": ("winstreak", "Most wins in a row", "number"),
    "maxConsecLosses": ("losestreak", "Most losses in a row", "number"),
    "grossProfit": ("grossprofit", "Gross profit", "number"),
    "grossLoss": ("grossloss", "Gross loss", "number"),
}
TRADE_TOPICS = tuple(topic for topic, _, _ in _FIGURES.values())


def stored_profits(row: Mapping) -> list[float] | None:
    """The profit of each stored trade of a run; None when they are not kept or cannot be read."""
    try:
        trades = load_result(row.get("result_sha256") or "").get("trades")
    except RunStoreError:
        return None
    profits = None if trades is None else [trade.get("pnl") for trade in trades]
    return None if profits is None or None in profits else profits


def trade_facts(run: int, profits: Sequence[float]) -> list[Fact]:
    stats = profit_stats(profits)
    return [
        Fact(float(stats[key]), unit, topic, label, run, key)
        for key, (topic, label, unit) in _FIGURES.items()
    ]
