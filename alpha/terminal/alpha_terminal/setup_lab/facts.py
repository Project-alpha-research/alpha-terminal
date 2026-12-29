"""The plain sentences about a setup's figures, the same words in every Setup Lab answer.

They stand apart from the study because each answer uses them, also those that draw their own
random dates. A sentence states what the figures show and never withholds a result.
"""

from __future__ import annotations

from alpha_terminal.setup_lab.controls import FEW_MATCHES


def plain_facts(row: dict, commission_pct: float) -> list[str]:
    """The plain facts about the figures of one horizon, where they hold."""
    facts = []
    if row["mean"] is not None and row["mean"] < 0:
        facts.append(
            "lost money, not after costs" if commission_pct == 0 else "lost money after costs"
        )
    if row["n"] == 1:
        facts.append("one match says nothing about random dates")
    elif 1 < row["n"] < FEW_MATCHES:
        facts.append(f"{row['n']} matches are too few for a range")
    if row["range"] is not None and row["range"][0] <= 0 <= row["range"][1]:
        facts.append("cannot be told apart from random dates")
    return facts


def lookahead_facts(check: dict) -> list[str]:
    """What `check_lookahead` saw, in sentences; none when it saw nothing."""
    facts = [
        f"Look-ahead suspected at bar {t}: the rule gave a different answer when later bars "
        "were removed or changed (a rule that reads the clock or random numbers does this too)."
        for t in check["flags"]
    ]
    if check["errors"]:
        facts.append(
            f"Look-ahead check: the rule raised an error on {check['errors']} of "
            f"{check['checked']} cut copies of the bars, so it was not checked there."
        )
    return facts


def horizon_facts(data: dict) -> list[str]:
    """The plain facts of each horizon."""
    facts = []
    for h, row in data["horizons"].items():
        facts += [f"h={h}: {fact}" for fact in plain_facts(row, data["commission_pct"])]
        if row["too_recent"]:
            word = "match" if row["too_recent"] == 1 else "matches"
            facts.append(f"{row['too_recent']} {word} too recent for h={h}")
        if row["overlap"]:
            facts.append(f"h={h}: matches overlap, so they are not independent")
    # Only a rule that is counted as trades has these shares.
    shares = [
        f"h={h} {row['held_share']:.0%}"
        for h, row in data["horizons"].items()
        if "held_share" in row
    ]
    if shares:
        facts.append(
            f"Share of the days in the market: {', '.join(shares)}. Near 100% the trades are "
            "nearly the same as holding, so they cannot differ much from random dates."
        )
    return facts
