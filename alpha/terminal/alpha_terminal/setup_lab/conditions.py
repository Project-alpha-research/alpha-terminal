"""A rule made of named conditions, so that a result can say which one a bar missed.

One function that answers True or False cannot say why it said no. Here each condition has a plain
name, and the rule is "all of them": `rule_of` gives that rule to every other Setup Lab call, and
`evaluate` keeps the answers of the conditions apart.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from alpha_terminal.setup_lab.load import SetupLabError
from alpha_terminal.setup_lab.study import Rule, answers

Conditions = Mapping[str, Rule]


def _names(conditions: Conditions) -> list[str]:
    if not conditions:
        raise SetupLabError(
            "Give at least one named condition, for example "
            '{"above the 200-day average": lambda d: d.close > d.close.rolling(200).mean()}.'
        )
    return list(conditions)


def evaluate(conditions: Conditions, df: pd.DataFrame) -> pd.DataFrame:
    """One True or False column per condition, one row per bar."""
    columns = {}
    for name in _names(conditions):
        try:
            columns[name] = answers(df, conditions[name])
        except SetupLabError as error:
            raise SetupLabError(f'Condition "{name}": {error}') from None
    return pd.DataFrame(columns, index=df.index)


def rule_of(conditions: Conditions) -> Rule:
    """One rule, True where every condition is."""
    _names(conditions)
    return lambda df: evaluate(conditions, df).all(axis=1)


def sentence(conditions: Conditions) -> str:
    names = _names(conditions)
    listed = ", ".join([*names[:-1], f"and {names[-1]}"]) if len(names) > 1 else names[0]
    return f"Buy at the next open when: {listed}."
