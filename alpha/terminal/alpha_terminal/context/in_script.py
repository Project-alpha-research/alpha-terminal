"""Outside data inside a strategy script, named in the notes of the test.

    from alpha_terminal.context.in_script import known
    vix = known(df, ["VIXCLS"])["VIXCLS"]

Why it is built this way: the data hash of a ledger row covers the bars only, so a test that also
read the VIX must say so in its notes. The look-ahead check runs the script again on shorter bars,
whose sentences count fewer bars; only the first sentence of each name, from the full run, is kept.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from alpha_terminal.context.known import known_on
from alpha_terminal.engine import state


def known(df: pd.DataFrame, names: Sequence[str], symbol: str | None = None) -> pd.DataFrame:
    """`known_on`, and inside an engine call one note for each name."""
    out = known_on(df, names, symbol)
    try:
        notes = state.current().notes
    except RuntimeError:  # no engine call: the owner reads the frame itself
        return out
    for sentence in out.attrs["known"]:
        name = sentence.split(": ", 1)[0]
        if not any(told.startswith(f"{name}: ") for told in notes):
            state.note(sentence)
    return out
