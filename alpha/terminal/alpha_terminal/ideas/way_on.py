"""Where an idea without code of its own can still be tested: the rankings by company filings.

Why it is built this way: value and the nine-part score need filings by their filing date, and the
module that ranks by them arrives apart from the library. So this one asks whether that module is
there and never imports it: a line that names a call which does not exist would send the owner
nowhere, and loading it would make every answer slower.
"""

from __future__ import annotations

import importlib.util

PACKAGE = "alpha_terminal.company"
_RANKINGS = {"value-book-to-market": "value", "f-score": "nine parts"}


def way_on(record_id: str) -> list[str]:
    """The line that names the call for this idea, or nothing."""
    ranking = _RANKINGS.get(record_id)
    if ranking is None:
        return []
    # The package first: a look for a module of a package that is missing raises an error.
    if not all(importlib.util.find_spec(name) for name in (PACKAGE, f"{PACKAGE}.ranks")):
        return []
    return [f'Try rank_companies("{ranking}").']
