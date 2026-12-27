"""The sentences of the checks in a report's deep view, each from the figures of one check.

Kept apart from `words`, which reads a ledger row: these read what `engine.checks` worked out from
the run's stored result, and only the deep view shows them. Like there, a sentence states a
measured fact and never grades it, and a check that could not be computed says so.
"""

from __future__ import annotations

from collections.abc import Mapping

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
