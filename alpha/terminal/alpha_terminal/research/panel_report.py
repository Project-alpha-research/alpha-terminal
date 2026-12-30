"""The words and the flat readings of a panel reading.

Why it is built this way: `panel_test` runs and records the look; what the result says about it is
kept here, so a change of wording never touches the run or the ledger. Nothing here calculates a
return and nothing decides anything.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import pandas as pd

from alpha_terminal.engine.clean import CONTRACTS_JOINED
from alpha_terminal.engine.costs import DEFAULT_COMMISSION_PCT as COMMISSION_PCT
from alpha_terminal.engine.split import MIN_BARS
from alpha_terminal.markets.bars import DAY_DEFINITION
from alpha_terminal.markets.universe import SMALL
from alpha_terminal.reports.words import NOT_DEFINED, wider_note
from alpha_terminal.research import panel_stats
from alpha_terminal.research.small_stocks import group_sentence
from alpha_terminal.text import chance

NO_FILLS = "A panel reading: no order fills were simulated."
NO_READING = "No day had enough markets, so no reading was made."
_SURVIVORS = "{} lists hold survivors only: delisted names are absent."
_LEFT_EARLIER = "Names that left before the library began are absent."
_NO_DIVIDENDS = "Prices leave dividends out."
FED_DAYS = 60  # more days than this before the first entry are worth a sentence
WIDE = "crypto-wide"  # the coins with those that left
CHOSEN = "You chose these markets knowing how they did."
_WINNERS = (
    "The markets are today's list. This flatters a rule that buys past winners, because many names "
    "are on the list because they rose."
)
# What the owner must know about the markets of one class. A class that is not here has no sentence.
# A name in braces is a fact of the call.
_CLASS_SENTENCES = {
    "stock": (_SURVIVORS.format("Stock"), _NO_DIVIDENDS),
    "etf": (_SURVIVORS.format("Fund"), _NO_DIVIDENDS),
    "crypto": (_SURVIVORS.format("Coin"),),
    "forex": (
        "Interest between the two currencies is left out. The pairs are made of about 20 "
        "currencies, so many of them rise and fall together.",
    ),
    "futures": (CONTRACTS_JOINED,),
    WIDE: (
        "{markets} coins, {left} of them left Binance.",
        "Only pairs that began on Binance by August 2020; coins born later are missing.",
        "Every coin pays the same commission here; small coins cost more in life.",
        "A day without a bar stays empty.",
    ),
}
_LISTED = ("stock", "etf", "crypto")  # the first sentence of these is `_SURVIVORS`
_FIXED_NOTES = (
    "Rank correlation and the three thirds are before costs. The two figures a year are after a "
    f"commission of {COMMISSION_PCT:.2f}% a side on each name replaced; top third minus all "
    "markets leaves the all-markets figure uncharged. Each return a year is compounded: the growth "
    "of all periods multiplied together and brought to one year; top third minus all markets is "
    "the difference of two such figures.",
    DAY_DEFINITION,
    NO_FILLS,
    "The luck number reads the top third after costs less all markets, not the top third's own "
    "return: a rising market is no skill.",
)


def class_sentences(call: dict) -> tuple[str, ...]:
    """The sentences on the markets of this class; the first line and the notes both carry them."""
    if call["asset_class"] == SMALL:
        return group_sentence(call["first_list_day"]), _NO_DIVIDENDS
    said = tuple(s.format_map(call) for s in _CLASS_SENTENCES.get(call["asset_class"], ()))
    if call.get("stopped") and call["asset_class"] in _LISTED:
        return _stopped_sentence(call["stopped"], call["markets"]), *said[1:]
    return said


def sentences_of(classes: Iterable[str], first_list_day: str | None = None) -> list[str]:
    """The sentences on the markets of several classes, each once."""
    calls = ({"asset_class": name, "first_list_day": first_list_day} for name in classes)
    return list(dict.fromkeys(said for call in calls for said in class_sentences(call)))


def winners_sentence(asset_class: str) -> str:
    """That today's list flatters a rule that buys past winners; "" for a class without it."""
    return _WINNERS if asset_class in ("stock", "crypto") else ""


def _stopped_sentence(stopped: int, markets: int) -> str:
    are, their = ("is", "its") if stopped == 1 else ("are", "their")
    return (
        f"{stopped} of these {markets} markets stopped trading and {are} in it to {their} last "
        f"day. {_LEFT_EARLIER}"
    )


def list_sentences(call: dict) -> list[str]:
    """That the markets are today's; none for all coins, which come from files, not from a list."""
    if call["asset_class"] == WIDE:
        return []
    since = f" since {call['first_list_day']}" if call["first_list_day"] else ""
    return [
        f"The markets are those on ALPHA's lists{since}, chosen with hindsight, "
        "not the list that existed on each past day."
    ]


def _fixed_notes(call: dict) -> list[str]:
    history = f"The history is from {call['first']} to {call['last']}."
    return [*class_sentences(call), *list_sentences(call), history, *_FIXED_NOTES]


def counted_line(call: dict, run_id: int, so_far: int) -> str:
    """How many tries the call added, and how many there are at its group of markets now.

    `call["repeat"]` is the earlier run of the same test.
    """
    if not run_id:
        return "Not recorded; not counted as a try."
    tries = "one try" if call["variants"] == 1 else f"{call['variants']} tries"
    more = f"; {so_far} tries so far"
    said = f"Counted as {tries} at {call['market']} (run {run_id}{more})."
    return call["repeat"].counted(run_id, said, more)


def notes_of(call: dict, whole: dict, skipped: int, look_notes: list[str]) -> list[str]:
    notes = _fixed_notes(call)
    periods = whole["periods"]
    if skipped:
        notes.append(
            f"{skipped} rebalance days were skipped: fewer than {panel_stats.MIN_MARKETS} "
            "markets had a factor value and a return."
        )
    if periods and not whole["ic_days"]:
        notes.append(
            "The rank correlation is not defined on any day because the factor does not vary "
            "across markets."
        )
    if not periods:
        notes.append(NO_READING)
    elif periods < MIN_BARS:
        notes.append(f"Only {periods} periods: its numbers say little.")
    if whole["mid"] > max(whole["top"], whole["bottom"]):
        notes.append("The middle third earned the most, so the return does not rise with the rank.")
    return notes + look_notes


def readings_of(
    call: dict,
    whole: dict,
    parts: dict,
    per_year: float,
    skipped: int,
    first_entry: pd.Timestamp | None,
    split: pd.Timestamp | None,
    looked: dict,
) -> dict:
    panel = {
        "Name": call["name"],
        "Horizon": call["horizon"],
        "Markets": call["markets"],
        "Days": call["days"],
        "FirstDay": call["first"],
        "LastDay": call["last"],
        "CostPct": COMMISSION_PCT,
        "PeriodsPerYear": per_year,
        "Periods": whole["periods"],
        "DaysSkipped": skipped,
        "IcDays": whole["ic_days"],
        "IcMean": whole["ic_mean"],
        "IcStd": whole["ic_std"],
        "IcPositiveShare": whole["ic_positive"],
        "TopMeanPct": whole["top"],
        "MidMeanPct": whole["mid"],
        "BottomMeanPct": whole["bottom"],
        "AllMeanPct": whole["all"],
        "Turnover": whole["turnover"],
        "TopReturnPerYearPct": whole["top_year"],
        "TopMinusAllPerYearPct": whole["spread_year"],
        "TopBeforeCostsPerYearPct": whole["top_year_before_costs"],
        "AllPerYearPct": whole["all_year"],
        "Sharpe": whole["sharpe"],
        "SpreadSharpe": whole["spread_sharpe_year"],
        "FirstEntry": "" if first_entry is None else f"{first_entry:%Y-%m-%d}",
        "SplitDate": "" if split is None else f"{split:%Y-%m-%d}",
        "LookaheadChecked": looked["checked"],
        "LookaheadFlags": looked["flags"],
        "LookaheadErrors": looked["errors"],
    }
    for side, figures in parts.items():
        panel[f"{side}Periods"] = figures["periods"]
        panel[f"{side}IcMean"] = figures["ic_mean"]
        panel[f"{side}TopReturnPerYearPct"] = figures["top_year"]
        panel[f"{side}TopMinusAllPerYearPct"] = figures["spread_year"]
    return {
        **{f"alphaPanel{key}": value for key, value in panel.items()},
        "alphaCostsOn": 1,
        "alphaCostPct": COMMISSION_PCT,
        "alphaCostFrom": "default",
        "alphaDataHash": call["data_hash"],
        "alphaScriptHash": call["script_hash"],
    }


def _before_costs(value: float | None) -> str:
    return f"({NOT_DEFINED if value is None else f'{value:+.1f}%'} before costs)"


def _a_year(value: float | None) -> str:
    return NOT_DEFINED if value is None else f"{value:+.1f}% a year"


def _side(readings: dict, side: str) -> str:
    key = f"alphaPanel{side}"
    return (
        f"rank correlation {readings[key + 'IcMean']:.3f}, "
        f"top third {_a_year(readings[key + 'TopReturnPerYearPct'])}, "
        f"top minus all {_a_year(readings[key + 'TopMinusAllPerYearPct'])} "
        f"({readings[key + 'Periods']} periods)"
    )


def _luck(readings: dict) -> str:
    above, best = readings["alphaProbSharpePositive"], readings["alphaDeflatedSharpe"]
    tries = readings["alphaTrialCount"]
    if above is None or best is None:
        return "Luck: not computed."
    said = f"Luck: the chance that the top third less all markets is above 0 is {chance(above)}"
    wider = wider_note(readings)
    if tries > 1:
        which = "that differ as much as yours" if wider else "without skill"
        said += f"; that it beats the best of {tries} tries {which}, {chance(best)}"
    return f"{said}. {wider}".rstrip()


def _second_cost(readings: dict) -> list[str]:
    """The line on the higher commission, for a group whose readings hold one."""
    if "alphaPanelSecondCostPct" not in readings:
        return []
    return [
        f"After costs of {readings['alphaPanelSecondCostPct']:.2f}% a side: "
        f"top third {_a_year(readings['alphaPanelSecondTopReturnPerYearPct'])}; top third minus "
        f"all markets {_a_year(readings['alphaPanelSecondTopMinusAllPerYearPct'])}. "
        "It is the same try, so it adds none."
    ]


def _fed_only(first: str, entry: str) -> str:
    """That the first days were not tested, when a long look-back leaves many of them."""
    if not entry or (pd.Timestamp(entry) - pd.Timestamp(first)).days <= FED_DAYS:
        return ""
    return f" The first ranking could be made for {entry}; the days before it only feed the rule."


def text_of(call: dict, readings: dict, notes: list[str], more: Sequence[str] = ()) -> str:
    """The whole text; `more` are the lines of a class that has readings of its own."""
    r = {key.removeprefix("alphaPanel"): value for key, value in readings.items()}
    first, last, h = call["first"], call["last"], call["horizon"]
    entry, split = r["FirstEntry"], r["SplitDate"]
    skipped = f" {r['DaysSkipped']} days skipped." if r["DaysSkipped"] else ""
    every = "bar" if h == 1 else f"{h} bars"
    about = [*class_sentences(call), *filter(None, [winners_sentence(call["asset_class"])])]
    head = [
        f"Panel test: {call['name']}. {call['markets']} {call['asset_class']} markets, "
        f"{call['days']} UTC days " + " ".join([f"({first} to {last}).", *about]),
        f"Rule: rank by the factor at the close of day t; buy at the next open; sell at the open "
        f"{h} {'day' if h == 1 else 'days'} later. Every {every}, so periods do not overlap. "
        f"Commission {COMMISSION_PCT:.2f}% a side.{_fed_only(first, entry)}",
    ]
    counted = counted_line(call, readings["alphaRunId"], readings["alphaTrialCount"])
    end = f"{NO_FILLS} {counted}"
    if not r["Periods"]:
        return "\n".join([*head, NO_READING, end])  # its readings are 0, and 0 is not a result
    if split:
        parts = (
            f"Earlier part ({entry} to {split}): {_side(readings, 'Earlier')}. "
            f"Recent part ({split} to {last}): {_side(readings, 'Recent')}."
        )
    else:
        parts = f"Earlier part only: from {entry}, {_side(readings, 'Earlier')}."
    said = [*_fixed_notes(call), wider_note(readings)]  # the line on luck holds the last one
    lines = [
        *head,
        f"Rank correlation of factor with the next return: mean {r['IcMean']:.3f}, "
        f"spread {r['IcStd']:.3f}, above 0 on {r['IcPositiveShare']:.0%} of {r['IcDays']} days."
        f"{skipped}",
        f"Return per period before costs: top third {r['TopMeanPct']:+.2f}%, "
        f"middle third {r['MidMeanPct']:+.2f}%, bottom third {r['BottomMeanPct']:+.2f}%, "
        f"all markets {r['AllMeanPct']:+.2f}%.",
        f"Top third replaces {r['Turnover']:.0%} of its names each period. After costs: "
        f"top third {_a_year(r['TopReturnPerYearPct'])} "
        f"{_before_costs(r['TopBeforeCostsPerYearPct'])}; "
        f"top third minus all markets {_a_year(r['TopMinusAllPerYearPct'])}; "
        f"the same markets held equally {_a_year(r['AllPerYearPct'])}, without costs.",
        _luck(readings),
        *_second_cost(readings),
        parts,
        *more,
        *(note for note in notes if note not in said),
        end,
    ]
    return "\n".join(lines)
