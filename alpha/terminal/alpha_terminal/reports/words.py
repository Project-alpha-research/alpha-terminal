"""The words of a report: labels, sentences and tables, all from one ledger row.

Why it is built this way: a page is a reading, never a verdict, so every sentence here states a
measured fact and no sentence grades it. The plain facts about a poor result are exactly two
(decision row 13 of 2026-12-08); no cut-off decides anything. The page draws and does not
calculate: the only arithmetic here is formatting. A value the row lacks drops its line instead of
raising, because an old row, an error row or a row of another kind must still make a page.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

from alpha_terminal.home.bars import NO_EDGE_LINE

# Whole words that grade a result. A test finds none of them in the text our code writes.
FORBIDDEN_WORDS = (
    "verdict",
    "proven",
    "validated",
    "supported",
    "rejected",
    "passed",
    "failed",
    "pass",
    "fail",
)
KIND_WORDS = {
    "run": "Backtest",
    "montecarlo": "Monte Carlo",
    "walkforward": "Walk-forward",
    "setup_lab": "Setup Lab",
    "setup_scan": "Setup scan",
    "setup_compare": "Setup beside comparisons",
    "setup_many": "Setup on many markets",
    "stress": "Harder look",
    "when_it_works": "When it works",
    "look": "Closer look",
    "setup_trade": "Setup trade",
    "event_days": "Event days",
}
SPLIT_NOTE = "The recent part is the last third of the bars by time."
SAVED_RUN = "Saved run"
CONFIRMATION_LINE = (
    "Confirmation: the forward test on new data. followed() from alpha_terminal.follow shows it "
    "for the ideas you follow."
)
NOT_DEFINED = "not defined"
SPLIT_NOT_COMPUTED = (
    "Split reading: not computed (it needs at least 2 bars with time between them)."
)
LOST_MONEY = "Lost money after costs."
NO_EDGE_FACT = "Cannot be told apart from no edge."

# One plain line per reading the ledger stores, in the order a page shows them.
READING_LABELS: dict[str, str] = {
    "netProfit": "Net profit",
    "sharpeRatio": "Sharpe ratio, a year",
    "totalTrades": "Number of trades",
    "maxDrawdownPct": "Worst fall of the equity, percent",
    "profitFactor": "Profit factor (gross profit divided by gross loss)",
    "alphaOosSharpe": "Out-of-sample Sharpe, a year",
    "alphaOosBars": "Bars in the out-of-sample part",
    "alphaCostsOn": "Costs are on (1 yes, 0 no)",
    "alphaCostPct": "Cost per side, percent of traded value",
    "alphaCostFrom": "Where the cost came from",
    "alphaCostTotal": "Total cost paid",
    "alphaBarsPerYear": "Bars in a year, as measured",
    "alphaSharpeBasis": "How the bars in a year were measured",
    "alphaTrialCount": "Tests counted for the luck adjustment",
    "alphaTrialCountNote": "What the count of tests leaves out",
    "alphaEarlierLooks": "Earlier tests counted on this market",
    "alphaDeflatedSharpe": "Chance the Sharpe beats the best no-skill try",
    "alphaOwnTrialCount": "Your own tests in that count, without the edge hunt",
    "alphaOwnDeflatedSharpe": "Chance the Sharpe beats the best of your own no-skill tries",
    "alphaProbSharpePositive": "Chance the true Sharpe is above zero",
    "alphaExpectedMaxSharpe": "Best Sharpe expected from no-skill tries, per bar",
    "alphaSharpeLow": "Sharpe range, low end (95% block-bootstrap interval, a year)",
    "alphaSharpeHigh": "Sharpe range, high end",
    "alphaLookaheadChecked": "Cut points checked for reading the future",
    "alphaLookaheadReruns": "Reruns of the script on cut data",
    "alphaLookaheadFlags": "Cut points where the script may read the future",
    "alphaLookaheadFirstBar": "First bar where the script may read the future",
    "alphaLookaheadErrors": "Reruns that raised an error while checking",
    "alphaFillsOutsideBar": "Fills outside their bar's low to high",
    "alphaSameBarTrades": "Trades that entered and left on the same bar",
    "alphaGrossLeverageMax": "Highest gross leverage reached",
    "alphaLeverageFlag": "Leverage above the limit (1 yes, 0 no)",
    "alphaFlatTrades": "Trades with no gain and no loss",
    "alphaProfitFactorCapped": "Profit factor was capped (1 yes, 0 no)",
    "alphaResampled": "What the paths resample",
    "alphaMeanBlock": "Mean block length of the resampled paths, bars",
    "alphaBarsPerPath": "Bars in each resampled path",
    "alphaRuinDrawdownPct": "Fall counted as ruin, percent",
    "alphaPermutations": "Shuffled histories tried",
    "alphaPermutationP": "Permutation p-value (share of shuffled histories that did as well)",
    "alphaPermutationSharpe": "Sharpe of the real history in the permutation test",
    "alphaPermutationErrors": "Reruns that raised an error",
    "alphaVariants": "Variants tried",
    "alphaVariantsFailed": "Variants that raised an error",
    "alphaRankedBy": "Variants ranked by",
    "alphaBestParams": "Best variant's parameters",
    "alphaProbOverfit": "Probability that the best variant is overfitted",
    "alphaPboSplits": "Splits used for that probability",
    "alphaSplitDate": "First day of the recent part",
    "alphaEarlierBars": "Bars in the earlier part",
    "alphaRecentBars": "Bars in the recent part",
    "alphaEarlierReturnPerYearPct": "Return a year of the earlier part, percent",
    "alphaRecentReturnPerYearPct": "Return a year of the recent part, percent",
    "alphaEarlierSharpe": "Sharpe of the earlier part",
    "alphaRecentSharpe": "Sharpe of the recent part",
    "alphaEarlierTrades": "Trades in the earlier part",
    "alphaRecentTrades": "Trades in the recent part",
    "alphaEarlierMaxDrawdownPct": "Worst fall of the earlier part, percent",
    "alphaRecentMaxDrawdownPct": "Worst fall of the recent part, percent",
    "alphaReturnPerYearPct": "Return a year of the strategy, percent",
    "alphaHoldReturnPerYearPct": "Return a year of holding the market, percent",
    "alphaHoldSharpe": "Sharpe of holding the market",
    "alphaHoldMaxDrawdownPct": "Worst fall of holding the market, percent",
    "alphaRandomDraws": "Draws of the same trades on random dates",
    "alphaRandomReturnPerYearPct": "Return a year on random dates, middle draw, percent",
    "alphaRandomLowPct": "Return a year on random dates, 5th percentile",
    "alphaRandomHighPct": "Return a year on random dates, 95th percentile",
    "alphaRandomBeatPct": "Random-date draws the strategy beat, percent",
    "alphaBarsFrom": "First bar tested",
    "alphaBarsTo": "Last bar tested",
    "alphaBarCount": "Bars tested",
    "alphaBarsDroppedWeekend": "Weekend stub bars dropped",
    "alphaBarsDroppedForming": "Unfinished bars dropped",
    "alphaBarsDroppedMisplaced": "Bars dropped for not being stamped at 00:00 UTC",
    "alphaBarsDroppedDuplicate": "Repeated days dropped",
    "alphaBarsDroppedBadClose": "Bars dropped for a missing or zero close",
    "alphaDataJumps": "One-day moves over 50% up or 30% down in the bars",
    "alphaDataGaps": "Holes over 7 days in the bars",
    "alphaDataSource": "Where the bars came from",
    "alphaDataHash": "Fingerprint of the bars",
    "alphaScriptHash": "Fingerprint of the script",
    "alphaEngine": "Engine",
    "alphaEngineVersion": "Engine version",
    "alphaRunId": "Run number in the ledger",
    "alphaDetail": "Details of the run",
    "alphaNotes": "Notes",
}
_PERCENT_OF_ONE = (
    "alphaDeflatedSharpe",
    "alphaOwnDeflatedSharpe",
    "alphaProbSharpePositive",
    "alphaProbOverfit",
)


def format_value(key: str, value: object) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int | float):
        if key in _PERCENT_OF_ONE:
            return f"{value * 100:.0f}%"
        if key.endswith("Pct"):
            return f"{value:.2f}%"
        return str(value) if isinstance(value, int) else f"{value:.2f}"
    return str(value)


def reading_lines(readings: Mapping[str, object]) -> list[str]:
    """Every reading as `label: value`; the ones without a label last, under their own key."""
    lines = [
        f"{label}: {_shown(key, readings[key])}"
        for key, label in READING_LABELS.items()
        if key in readings and key != "alphaNotes"
    ]
    extra = sorted(k for k in readings if k.startswith("alpha") and k not in READING_LABELS)
    return lines + [f"{key}: {_shown(key, readings[key])}" for key in extra]


def _shown(key: str, value: object) -> str:
    return NOT_DEFINED if value is None else format_value(key, value)


def day(ts: int | None) -> str:
    return "" if ts is None else datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%d")


def market_parts(row: Mapping) -> tuple[str, str]:
    """The symbol and the timeframe of a row, read from `market` and never from `timeframe`,
    which is empty for Monte Carlo and walk-forward rows."""
    symbol, _, frame = str(row.get("market") or "").partition("|")
    return symbol or "UNKNOWN", frame


def text_table(rows: Sequence[Sequence[str]]) -> str:
    """Columns separated by two spaces and padded to the widest cell, for a `mono` block."""
    widths = [max(len(row[col]) for row in rows) for col in range(len(rows[0]))]
    return "\n".join(
        "  ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)).rstrip() for row in rows
    )


def _readings(row: Mapping) -> Mapping:
    return row.get("readings") or {}


def _sharpe_sentence(row: Mapping) -> str | None:
    readings = _readings(row)
    if readings.get("sharpeRatio") is not None:
        name, value = "Sharpe", readings["sharpeRatio"]
    elif readings.get("alphaOosSharpe") is not None:
        name, value = "Out-of-sample Sharpe", readings["alphaOosSharpe"]
    else:
        return None
    costs = row.get("costs") or {}
    pct = costs.get("pct")
    if costs.get("on") is True and pct is not None:
        return f"{name} {value:.2f} a year, after costs of {pct:.2f}% a side."
    return f"{name} {value:.2f} a year, not after costs."


def _range_sentence(readings: Mapping) -> str | None:
    low, high = readings.get("alphaSharpeLow"), readings.get("alphaSharpeHigh")
    # A range of 0.0 to 0.0 means the check did not compute one.
    if low is None or high is None or (low, high) == (0.0, 0.0):
        return None
    return f"Sharpe range (95% block-bootstrap interval): {low:.2f} to {high:.2f} a year."


def _deflated_sentence(row: Mapping) -> str | None:
    readings = _readings(row)
    deflated, tries = readings.get("alphaDeflatedSharpe"), readings.get("alphaTrialCount")
    if deflated is None or tries is None:
        return None
    walk = row.get("kind") == "walkforward"
    judged = "the best variant's Sharpe over all bars" if walk else "this Sharpe"
    sentence = (
        f"Deflated Sharpe {format_value('alphaDeflatedSharpe', deflated)}: "
        f"the chance {judged} beats the best of {tries} no-skill tries."
    )
    note = str(readings.get("alphaTrialCountNote") or "").rstrip(".")
    return f"{sentence} {note[:1].upper() + note[1:]}." if note else sentence


def _lookahead_sentence(readings: Mapping) -> str | None:
    flags = readings.get("alphaLookaheadFlags")
    if flags is None:
        return None
    if flags > 0:
        return (
            f"Look-ahead suspected at {flags} cut points: may read future bars; "
            "a stop inside the bar or unseeded random numbers can also cause this."
        )
    if (readings.get("alphaLookaheadChecked") or 0) > 0:
        return f"Look-ahead: none found in {readings.get('alphaLookaheadReruns') or 0} reruns."
    return "Look-ahead: not checked."


def _fills_sentence(readings: Mapping) -> str | None:
    fills = readings.get("alphaFillsOutsideBar")
    if fills is None or fills <= 0:
        return None
    return (
        f"{fills} fills lie outside their bar's low to high: such trades could not have happened."
    )


def error_line(row: Mapping) -> str | None:
    if "error" not in (row.get("labels") or []):
        return None
    return f"Run {row.get('run_index')} ended with an error, so it has no figures."


def run_line(row: Mapping, lead: str) -> str:
    market = " ".join(part for part in market_parts(row) if part)
    kind = KIND_WORDS.get(row.get("kind"), str(row.get("kind")))
    return f"{lead}: run {row['run_index']}, {kind}, {market}."


def headline_lines(row: Mapping, lead: str = "Last run") -> list[str]:
    """The compact view's sentences. A key the row lacks drops its line."""
    readings = _readings(row)
    detail = readings.get("alphaDetail")
    trades = readings.get("totalTrades")
    lines = [
        None if row.get("run_index") is None else run_line(row, lead),
        f"Details: {detail}." if detail else None,
        _sharpe_sentence(row),
        _range_sentence(readings),
        _deflated_sentence(row),
        None if trades is None else f"Trades: {format_value('totalTrades', trades)}.",
        _lookahead_sentence(readings),
        _fills_sentence(readings),
    ]
    return [line for line in lines if line]


def split_table(row: Mapping) -> str | None:
    """The earlier part beside the recent part; no word compares them."""
    if row.get("kind") == "walkforward":
        return None
    readings = _readings(row)
    split = readings.get("alphaSplitDate")
    if not split:
        return SPLIT_NOT_COMPUTED

    def pair(name: str, fmt: str, unit: str = "") -> list[str]:
        cells = [readings.get(f"alpha{part}{name}") for part in ("Earlier", "Recent")]
        return [NOT_DEFINED if cell is None else format(cell, fmt) + unit for cell in cells]

    return text_table(
        [
            ["Split reading", "Earlier part", "Recent part"],
            [
                "Dates",
                f"{day(row.get('bars_from'))} to {split}",
                f"{split} to {day(row.get('bars_to'))}",
            ],
            ["Bars", *pair("Bars", "")],
            ["Return a year", *pair("ReturnPerYearPct", ".1f", "%")],
            ["Sharpe", *pair("Sharpe", ".2f")],
            ["Trades", *pair("Trades", "")],
            ["Worst fall", *pair("MaxDrawdownPct", ".1f", "%")],
        ]
    )


def plain_reading(row: Mapping) -> list[str]:
    """The two plain facts about a poor result, and nothing else."""
    readings = _readings(row)
    facts = []
    if (readings.get("netProfit") or 0) < 0:
        facts.append(LOST_MONEY)
    low, high = readings.get("alphaSharpeLow"), readings.get("alphaSharpeHigh")
    # A range of 0.0 to 0.0 means the check did not compute one.
    if low is not None and high is not None and (low, high) != (0.0, 0.0) and low <= 0 <= high:
        facts.append(NO_EDGE_FACT)
    return facts


def footer_line(row: Mapping) -> str:
    _, frame = market_parts(row)
    frame = "daily" if frame == "1d" else frame
    bars = f"{frame} bars" if frame else "bars"
    last = day(row.get("bars_to")) or "unknown"
    return f"{NO_EDGE_LINE} UTC {bars}; last bar {last}; survivors only."


CHECKS_MISSING = "Checks: not computed (this run's stored result is missing or damaged)."
BREAK_EVEN_OFF = "Break-even cost: not computed (costs off, or no profit before costs)."
_SE = "Standard error of the yearly Sharpe:"
_TRACK = "Track record needed:"


def kit_lines(kit: Mapping | None, bar_count: int) -> list[str]:
    """The standard error and the track record needed; `None` is a kit that could not be read."""
    if kit is None:
        return [
            f"{_SE} not computed (fewer than three returns, or returns that do not vary).",
            f"{_TRACK} not computed (fewer than three returns, or returns that do not vary).",
        ]
    if kit["se_annual"] is None:
        return [f"{_SE} not defined for this run.", f"{_TRACK} not defined for this run."]
    se = f"{_SE} {kit['se_annual']:.2f}."
    if kit["min_bars"] is None:
        return [se, f"{_TRACK} not defined, because the Sharpe is not above 0."]
    return [
        se,
        f"{_TRACK} about {kit['min_bars']:,} bars ({kit['min_years']:.1f} years) for 95% "
        "confidence that the true Sharpe is above 0, at the Sharpe measured. "
        f"This run has {bar_count:,} bars.",
    ]


def streaks_line(found: Mapping | None) -> str:
    if found is None:
        return (
            "Trade streaks: not computed (fewer than three trades, or wins and losses not both "
            "present)."
        )
    runs, expected = found["runs"], found["expected"]
    if runs == expected:
        way = "come about as often as chance would give"
    else:
        way = (
            "clump together more" if runs < expected else "alternate more"
        ) + " than chance would give"
    return (
        f"Trade streaks: {runs} runs of wins and losses, against {expected:.1f} expected by "
        f"chance (p {found['p']:.2f}): wins and losses {way}."
    )


def concentration_line(found: Mapping | None) -> str:
    if found is None:
        return "Profit concentration: not computed (no trades, or no net profit)."
    return (
        f"Profit concentration: the best {found['top']} of {found['trades']} trades made "
        f"{found['top_share']:.0%} of the net profit; without the single best trade the net "
        f"would be {found['without_best']:,.0f}."
    )


def break_even_line(rate: float | None) -> str:
    if rate is None:
        return BREAK_EVEN_OFF
    return (
        f"Break-even cost: above about {rate:.2f}% a side, this run's profit would be gone "
        "(costs taken to scale with the rate)."
    )
