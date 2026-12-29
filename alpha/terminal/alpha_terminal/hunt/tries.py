"""The rows of the hunt in the one run ledger: every idea is a try, and it is counted once.

A step writes one row of the kind `hunt` with the number of ideas it read and their Sharpes a day,
less the group. It names the markets it read, so that a test of one of them knows of these tries.
The coin tosses are named in the row and are no tries: they are never among the ideas to choose
from, so the best of them can never be taken for an edge. The second looks are a row of the kind
`hunt_look` with no try: another reading of ideas that are counted already. A row carries the hash
of the sorted keys of its ideas. A step that was killed is done again with the same ideas, finds
the row by that hash and does not write it twice.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

import pandas as pd

from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.engine.looks import write_look
from alpha_terminal.engine.stats import measured_bars_per_year
from alpha_terminal.hunt.makers import GROUNDS, TOSS
from alpha_terminal.hunt.store import DONE, Store

NOT_RECORDED = "Not recorded"  # how the sentence of `write_look` begins
_EPOCH = pd.Timestamp("1970-01-01")


def facts_of(search: object, look: object, cut: pd.Timestamp) -> dict:
    """What a text says about the two parts, and what a ledger row holds of the search."""
    days, later = search.close.index, look.close[look.close.index > cut]
    after = later.index
    ends = [
        str(index[place])[:10] if len(index) else "" for index in (days, after) for place in (0, -1)
    ]
    return {
        "search_markets": search.close.shape[1],
        "look_markets": look.close.shape[1],
        "search_from": ends[0],
        "search_to": ends[1],
        "look_from": ends[2],
        "look_to": ends[3],
        "search_years": (days[-1] - days[0]).days / 365.25 if len(days) else 0.0,
        "look_years": (after[-1] - after[0]).days / 365.25 if len(after) else 0.0,
        "search": _bars(search.close),
        "look": _bars(later),
    }


def _bars(close: pd.DataFrame) -> dict:
    """The bars a ledger row speaks of: the markets, the days and a hash of the prices."""
    seconds = ((close.index - _EPOCH) // pd.Timedelta(seconds=1)).to_numpy()
    hashed = pd.util.hash_pandas_object(close, index=True).to_numpy().tobytes()
    return {
        "symbols": [str(symbol) for symbol in close.columns],
        "bars_from": int(seconds[0]) if len(seconds) else None,
        "bars_to": int(seconds[-1]) if len(seconds) else None,
        "bar_count": len(seconds),
        "bars_per_year": measured_bars_per_year(seconds),
        "data_hash": hashlib.sha256(hashed).hexdigest()[:16],
    }


def count(store: Store, hunt: dict) -> str:
    """One ledger row for the ideas read and not counted yet; a sentence when it fails."""
    ideas = store.uncounted(hunt["hunt"])
    if not ideas:
        return ""
    real = [idea for idea in ideas if idea["maker"] != TOSS]
    sharpes = [idea["search_sharpe"] for idea in real if idea["search_sharpe"] is not None]
    key = hash_of([idea["key"] for idea in ideas])
    more = {"variants": len(real), "variant_sharpes": sharpes, "labels": []}
    more |= {"coin_tosses": len(ideas) - len(real)} | json.loads(hunt["facts"])["search"]
    trouble = append(hunt, "hunt", key, more)
    if not trouble:
        store.set_counted([idea["number"] for idea in ideas])
    return trouble


def count_formulas(hunt: dict) -> str:
    """One row for a formula search: every different formula that got a score is a try.

    The ideas made from the best of them are counted again when they are read as an account, because
    each hold is one more look at them.
    """
    facts = json.loads(hunt["facts"] or "{}")
    if "formulas" not in facts:
        return ""
    made = facts["formulas"]
    more = {"variants": made["scored"], "variant_sharpes": [], "labels": ["formula-search"]}
    more |= {"formulas_without_a_score": made["failed"]} | facts["search"]
    return append(hunt, "hunt", made["key"], more)


def count_looks(store: Store, hunt: dict) -> str:
    """One row for the second looks the hunt gives out; a sentence when it fails.

    They are another reading of ideas that are counted already, so they add no try.
    """
    chosen = json.loads(hunt["chosen"] or "[]")
    if not chosen:
        return ""
    key = hash_of([store.idea(idea)["key"] for idea in chosen], "second look")
    return append(hunt, "hunt_look", key, look_row(json.loads(hunt["facts"]), chosen))


def count_again(store: Store) -> str:
    """The rows that a kill or a locked ledger left out; a sentence when one still fails."""
    said = []
    for hunt in store.hunts():
        failed = NOT_RECORDED in (hunt["note"] or "")
        trouble = count_formulas(hunt) if failed or hunt["state"] != DONE else ""
        if not (failed or trouble or store.uncounted(hunt["hunt"])):
            continue
        trouble = trouble or count(store, hunt) or (count_looks(store, hunt) if failed else "")
        if failed or trouble:
            store.set_hunt(hunt["hunt"], note=trouble)
        said.append(trouble)
    return next(filter(None, said), "")


def look_row(facts: dict, numbers: list[int]) -> dict:
    after = {"looked_from": facts["look_from"], "looked_to": facts["look_to"], "ideas": numbers}
    row = {"variants": 0, "variant_sharpes": [], "labels": ["second-look"], "looks": after}
    return row | facts["look"]


def hash_of(keys: Sequence[str], what: str = "") -> str:
    return hashlib.sha256("\n".join([what, *sorted(keys)]).encode()).hexdigest()


def append(hunt: dict, kind: str, key: str, more: dict) -> str:
    """Write the row unless a step before a kill wrote it; a sentence when it cannot be written."""
    try:
        if any(row.get("look_key") == key for row in read_rows()):
            return ""
    except LedgerError:
        pass  # the write that follows fails the same way and says so
    ground = GROUNDS[hunt["ground"]]
    row = {
        "source": "hunt",
        "kind": kind,
        "symbol": "",
        "timeframe": "1d",
        "market": ground.market,
        "look_key": key,
        "data": [],
        "options": {
            "hunt": hunt["hunt"],
            "horizon": 1,  # the Sharpes are those of a day
            "ground": ground.name,
            "cut": hunt["cut"],
            "commission_pct": ground.cost,
        },
        "costs": {"on": ground.cost > 0, "pct": ground.cost, "from": "ground", "total": None},
        "readings": {},
        "error": None,
        "family": None,
    }
    return write_look(row | more)[1]
