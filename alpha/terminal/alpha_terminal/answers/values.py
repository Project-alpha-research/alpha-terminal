"""Whether a written number is a stored value, at the precision it was written with.

Why it is built this way: people round. A figure is compared at its own decimals, an amount of money
also at its zeros, and a difference with room for two rounded figures. A count is never rounded:
"about 90 trades" for 86 is another number.
"""

from __future__ import annotations

from alpha_terminal.answers.facts import Fact

_COUNTS = ("trades", "tries", "bars", "winners", "losers", "winstreak", "losestreak")
_LOSSES = ("avgloss", "maxloss", "grossloss")  # stored below zero, mostly written without a sign
_AMOUNTS = ("", "profit", "commission", "avgtrade", "avgwin", "maxwin", "grossprofit", *_LOSSES)


def equals(written: str, fact: Fact, loss: bool, topic: str) -> bool:
    """The stored value, rounded to the decimals that were written, is the number written. An
    amount may also be rounded to its zeros: 14,917 is "about 15,000"."""
    percent = written.endswith("%")
    if percent and fact.unit == "number" or not percent and fact.unit == "percent":
        return False
    text = written.rstrip("%").replace(",", "")
    decimals = len(text.partition(".")[2])
    stored = fact.value * (100 if percent and fact.unit == "share" else 1)
    said = float(text)
    if said > 0 and (loss or fact.topic in _LOSSES):
        stored = abs(stored)
    if fact.topic == "fall":  # a fall is stored without a sign, and many people write -18.3%
        said = abs(said)
    unit, digits = 10.0**-decimals, text.lstrip("+-")
    amount = not percent and topic in _AMOUNTS and fact.topic not in _COUNTS
    if amount and not decimals and len(digits.rstrip("0")) >= 2:
        unit = 10.0 ** (len(digits) - len(digits.rstrip("0")))
    return abs(stored - said) <= 0.5 * unit + 1e-9 * max(1.0, abs(stored))


def is_apart(written: str, points: bool, gap: Fact) -> bool:
    """The difference is the number written. People subtract rounded figures, so one unit of the
    last decimal is allowed; "lower" says the sign."""
    percent = written.endswith("%") or (points and gap.unit != "number")
    if percent == (gap.unit == "number"):
        return False
    text = written.rstrip("%").replace(",", "")
    value = gap.value * (100 if gap.unit == "share" else 1)
    room = 10 ** -len(text.partition(".")[2])
    return abs(value - abs(float(text))) <= room + 1e-9 * max(1.0, value)
