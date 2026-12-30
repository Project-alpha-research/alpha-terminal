"""The words of a report: sentences and tables, all from one ledger row.

Why it is built this way: a page is a reading, never a verdict, so every sentence here states a
measured fact and no sentence grades it. The plain facts about a poor result are exactly two
(decision row 13 of 2026-12-08); no cut-off decides anything. The page draws and does not
calculate: the only arithmetic here is formatting. A value the row lacks drops its line instead of
raising, because an old row, an error row or a row of another kind must still make a page.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from alpha_terminal.engine.ledger import main_sharpe
from alpha_terminal.engine.lookahead import OTHER_CAUSES
from alpha_terminal.engine.trials import WIDER_THAN_LUCK
from alpha_terminal.home.bars import NO_EDGE_LINE
from alpha_terminal.reports.labels import PERCENT_OF_ONE, READING_LABELS
from alpha_terminal.text import day
from alpha_terminal.text import table as text_table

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
SPLIT_NOTE = "The recent part is the last third of the bars by time."
SAVED_RUN = "Saved run"
CONFIRMATION_LINE = (
    "Confirmation: the forward test on new data. "
    "Ask the assistant how the ideas you follow are doing."
)
NOT_DEFINED = "not defined"
SPLIT_NOT_COMPUTED = (
    "Split reading: not computed (it needs at least 2 bars with time between them)."
)
LOST_MONEY = "Lost money after costs."
NO_EDGE_FACT = "Cannot be told apart from no edge."
# The ledger keeps the note under its old words, which older rows and the assistant's rules hold.
_ONLY_RECORDED = "lower bound: only the tests recorded"
TRIES_WORDS = (
    "Only the tests recorded in this terminal are counted. "
    "With more tries the chance would be lower."
)

# Two digits would show these small numbers as nothing.
_DIGITS = {"alphaExpectedMaxSharpe": 4, "alphaPermutationP": 3}


def format_value(key: str, value: object) -> str:
    if key == "alphaTrialCountNote":
        return _tries_note(value)
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int | float):
        if key in PERCENT_OF_ONE:
            return f"{value * 100:.0f}%"
        if key.endswith("Pct"):
            return f"{value:.2f}%"
        return str(value) if isinstance(value, int) else f"{value:.{_DIGITS.get(key, 2)}f}"
    return str(value)


def _tries_note(note: object) -> str:
    """What the count of tries leaves out, as a sentence: "lower bound" does not say of what."""
    said = str(note or "").rstrip(".")
    if said.startswith(_ONLY_RECORDED):
        return TRIES_WORDS
    return f"{said[:1].upper() + said[1:]}." if said else ""


def split_notes(notes: object) -> list[str]:
    """Each note alone. The ledger joins them with "; ", and a note can hold a "; " itself; each
    note ends with a full stop."""
    if not isinstance(notes, list):
        notes = re.split(r"(?<=\.); ", str(notes or ""))
    return [str(note) for note in notes if note]


def wider_note(readings: Mapping) -> str:
    """The note that the tries differ more than luck makes them; "" for a run without it."""
    notes = split_notes(readings.get("alphaNotes"))
    return next((note for note in notes if note.startswith(WIDER_THAN_LUCK)), "")


def reading_rows(readings: Mapping[str, object]) -> list[list[str]]:
    """Every reading as its label and its value; one without a label is last, under its key."""
    rows = [
        [label, _shown(key, readings[key])]
        for key, label in READING_LABELS.items()
        if key in readings and key != "alphaNotes"
    ]
    extra = sorted(k for k in readings if k.startswith("alpha") and k not in READING_LABELS)
    return rows + [[key, _shown(key, readings[key])] for key in extra]


def _shown(key: str, value: object) -> str:
    return NOT_DEFINED if value is None else format_value(key, value)


def market_parts(row: Mapping) -> tuple[str, str]:
    """The symbol and the timeframe of a row, read from `market` and never from `timeframe`,
    which is empty for Monte Carlo and walk-forward rows."""
    symbol, _, frame = str(row.get("market") or "").partition("|")
    return symbol or "UNKNOWN", frame


def _readings(row: Mapping) -> Mapping:
    return row.get("readings") or {}


def _sharpe_sentence(row: Mapping) -> str | None:
    value, name = main_sharpe(row)
    if value is None:
        return None
    costs = row.get("costs") or {}
    pct = costs.get("pct")
    if costs.get("on") is True and pct is not None:
        return f"{name} {value:.2f} a year, after costs of {pct:.2f}% a side."
    return f"{name} {value:.2f} a year, not after costs."


def range_sentence(readings: Mapping) -> str | None:
    low, high = readings.get("alphaSharpeLow"), readings.get("alphaSharpeHigh")
    # A range of 0.0 to 0.0 means the check did not compute one.
    if low is None or high is None or (low, high) == (0.0, 0.0):
        return None
    # The "z" takes the minus from a value that rounds to zero.
    return (
        f"Sharpe range: {low:z.2f} to {high:z.2f} a year. This is a 95% range, made by drawing "
        "the days of this test again many times, in blocks."
    )


def _deflated_sentence(row: Mapping) -> str | None:
    readings = _readings(row)
    deflated, tries = readings.get("alphaDeflatedSharpe"), readings.get("alphaTrialCount")
    if deflated is None or tries is None:
        return None
    walk = row.get("kind") == "walkforward"
    judged = "the best variant's Sharpe over all bars" if walk else "this Sharpe"
    wider = wider_note(readings)
    best = f"{tries} tries that differ as much as yours" if wider else f"{tries} no-skill tries"
    sentence = (
        f"Deflated Sharpe {format_value('alphaDeflatedSharpe', deflated)}: "
        f"the chance {judged} beats the best of {best}."
    )
    return " ".join(
        filter(None, [sentence, wider, _tries_note(readings.get("alphaTrialCountNote"))])
    )


def _trades_sentence(readings: Mapping) -> str | None:
    trades, flat = readings.get("totalTrades"), readings.get("alphaFlatTrades") or 0
    if trades is None:
        return None
    nothing = f", {flat} of them without a gain or a loss" if flat > 0 else ""
    return f"Trades: {format_value('totalTrades', trades)}{nothing}."


def _lookahead_sentence(row: Mapping) -> str | None:
    readings = _readings(row)
    flags = readings.get("alphaLookaheadFlags")
    if flags is None:
        return None
    if flags > 0:
        # A portfolio test counts the markets whose trades moved.
        where = "on {} markets" if row.get("kind") == "portfolio_test" else "at {} cut points"
        return f"Look-ahead suspected {where.format(flags)}: may read future bars; {OTHER_CAUSES}"
    if readings.get("alphaBestPriceFlag"):
        return (
            f"Look-ahead suspected: {readings.get('alphaBestPriceFills')} fills are at the best "
            "price of their bar, which nobody knows before the bar ends."
        )
    checked, reruns = (readings.get(f"alphaLookahead{name}") for name in ("Checked", "Reruns"))
    if (checked or 0) > 0:
        # Only the engine's own runs count their reruns.
        looked = f"at {checked} cut points" if reruns is None else f"in {reruns} reruns"
        return f"Look-ahead: none found {looked}."
    return "Look-ahead: not checked."


def _fills_sentence(readings: Mapping) -> str | None:
    fills = readings.get("alphaFillsOutsideBar")
    if fills is None or fills <= 0:
        return None
    return (
        f"{fills} fills lie outside their bar's low to high: such trades could not have happened."
    )


def kind_words(kind: object) -> str:
    """A kind as the owner reads it: `rank_account` is "Rank account"."""
    return KIND_WORDS.get(kind) or str(kind).replace("_", " ").capitalize()


def error_line(row: Mapping) -> str | None:
    if "error" not in (row.get("labels") or []):
        return None
    return f"Run {row.get('run_index')} ended with an error, so it has no figures."


def run_line(row: Mapping, lead: str) -> str:
    market = " ".join(part for part in market_parts(row) if part)
    return f"{lead}: run {row['run_index']}, {kind_words(row.get('kind'))}, {market}."


def headline_lines(row: Mapping, lead: str = "Last run") -> list[str]:
    """The compact view's sentences. A key the row lacks drops its line."""
    readings = _readings(row)
    detail = readings.get("alphaDetail")
    lines = [
        None if row.get("run_index") is None else run_line(row, lead),
        f"Details: {detail}." if detail else None,
        _sharpe_sentence(row),
        range_sentence(readings),
        _deflated_sentence(row),
        _trades_sentence(readings),
        _lookahead_sentence(row),
        _fills_sentence(readings),
    ]
    return [line for line in lines if line]


def split_table(row: Mapping) -> str | None:
    """The earlier part beside the recent part, then holding in both; no word compares them."""
    if row.get("kind") == "walkforward":
        return None
    readings = _readings(row)
    split = readings.get("alphaSplitDate")
    if not split:
        return SPLIT_NOT_COMPUTED

    def pair(name: str, fmt: str, unit: str = "", whose: str = "") -> list[str]:
        cells = [readings.get(f"alpha{whose}{part}{name}") for part in ("Earlier", "Recent")]
        return [NOT_DEFINED if cell is None else format(cell, fmt) + unit for cell in cells]

    held = [
        ["Holding, return a year", *pair("ReturnPerYearPct", ".1f", "%", "Hold")],
        ["Holding, Sharpe", *pair("Sharpe", ".2f", whose="Hold")],
        ["Holding, worst fall", *pair("MaxDrawdownPct", ".1f", "%", "Hold")],
    ]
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
            # An older run has no parts of holding.
            *(held if "alphaHoldEarlierReturnPerYearPct" in readings else []),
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
    share = found["p"] * 100
    count = "fewer than 1" if share < 0.5 else f"about {int(share + 0.5)}"
    return (
        f"Trade streaks: {found['runs']} runs of wins and losses, against "
        f"{found['expected']:.1f} expected by chance (p {found['p']:.2f}): of 100 random orders of "
        f"these trades, {count} are at least this far from the expected number. Fewer runs than "
        "expected mean clumps, more mean that wins and losses take turns."
    )


def left_out_line(empty: int) -> str:
    """How many trades the two checks above it do not count."""
    one = empty == 1
    return (
        f"{empty} trade{'' if one else 's'} held no money and {'is' if one else 'are'} left out "
        "here."
    )


def concentration_line(found: Mapping | None, readings: Mapping) -> str:
    """Interest on idle cash is in the net profit and in no trade, so a run with it says less."""
    earned = bool(readings.get("alphaCashInterest"))
    if found is None:
        none = "the trades made no profit" if earned else "no net profit"
        return f"Profit concentration: not computed (no trades, or {none})."
    whole, rest = ("trades' profit", "that profit") if earned else ("net profit", "the net")
    return (
        f"Profit concentration: the best {found['top']} of {found['trades']} trades made "
        f"{found['top_share']:.0%} of the {whole}; without the single best trade {rest} "
        f"would be {found['without_best']:,.0f}."
    )


def break_even_line(rate: float | None) -> str:
    if rate is None:
        return BREAK_EVEN_OFF
    return (
        f"Break-even cost: above about {rate:.2f}% a side, this run's profit would be gone "
        "(costs taken to scale with the rate)."
    )
