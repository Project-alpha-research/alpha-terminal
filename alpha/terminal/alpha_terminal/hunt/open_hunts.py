"""The open hunts of a ground: which one takes the waiting ideas, and which go on beside it.

A hunt gives out its second looks once, so an idea that comes later would never have a chance of
one there. That is why a ground can have two open hunts: one at its looks, and one with new ideas.
`start` sets both to work, and the makers and `add` ask here where an idea belongs.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime

import pandas as pd

from alpha_terminal.hunt import bred, summary
from alpha_terminal.hunt.makers import FAMILIES, Ground, make_ideas
from alpha_terminal.hunt.store import DONE, SEARCHING, STOPPED, Store


def without_search(families: tuple[str, ...] | None) -> tuple[str, ...] | None:
    return families and tuple(name for name in families if name != bred.FAMILY)


def hunt_for(
    store: Store,
    ground: Ground,
    families: tuple[str, ...] | None,
    until: str | None,
    cut: pd.Timestamp,
) -> tuple[int | None, int]:
    """The hunt with the waiting ideas of this ground, and how many ideas came new into it.

    That is an open hunt or a new one. When no idea waits, it is the newest open hunt, or None.
    """
    ideas = make_ideas(ground, store.search_view(), families)
    stored = store.ideas()
    held = set(stored["key"])
    fresh = [idea for idea in ideas if idea.key not in held]
    open_ones = [h for h in store.hunts() if h["ground"] == ground.name and h["state"] != DONE]
    # Once the second looks are given out, new ideas are a hunt of their own.
    going = next((h["hunt"] for h in open_ones if h["chosen"] is None), None)
    # So are ideas that a hunt with a last day left behind.
    left = [
        h["hunt"]
        for h in store.hunts()
        if h["ground"] == ground.name and h["chosen"] is not None and store.waiting(h["hunt"], 1)
    ]
    lost = _without_data(stored, ground)
    breeds = bred.asked(families) and len(ground.symbols()) >= bred.MIN_MARKETS
    if breeds and _search_at_its_looks(open_ones, until):
        if going is None and not (fresh or lost):
            return open_ones[-1]["hunt"], 0
        # The other kinds are a hunt of their own, beside the one at its looks.
        families, breeds = without_search(families), False
    if going is None and (fresh or left or lost or breeds):
        going = _new_hunt(store, ground, families, until, cut, SEARCHING)
    elif breeds:  # an open hunt takes the search in
        asked = json.loads(store.hunt(going)["families"] or "null") or FAMILIES
        store.set_hunt(going, families=json.dumps(list(dict.fromkeys([*asked, *families]))))
    for old in left:
        store.hand_over(old, going)
    store.search_again(lost, going)
    if going is not None:
        return going, store.put(fresh, going) + len(lost)
    return (open_ones[-1]["hunt"] if open_ones else None), 0


def _without_data(ideas: pd.DataFrame, ground: Ground) -> list[int]:
    """The ideas of this ground that have no number because a file was missing.

    Only `start` asks for them: a step that took them up again would never come to an end.
    """
    lost = ideas["error"].map(summary.missing_data).astype(bool) & ideas["look_p"].isna()
    return ideas.loc[lost & (ideas["ground"] == ground.name), "number"].tolist()


def at_their_looks(store: Store, ground: Ground, but: int) -> list[dict]:
    """The open hunts of this ground, without `but`, that have given out their second looks."""
    return [
        hunt
        for hunt in store.hunts()
        if hunt["ground"] == ground.name
        and hunt["state"] != DONE
        and hunt["chosen"] is not None
        and hunt["hunt"] != but
    ]


def _search_at_its_looks(open_ones: Sequence[dict], until: str | None) -> dict | None:
    """The open hunt whose formulas are bred and whose second looks are chosen but not all made.

    To go on with it must not breed and count thousands of formulas again. When its last day came
    before the breeding, only the same day goes on with it: a later one asks for the search itself.
    """
    for hunt in open_ones:
        same_day = until is not None and until == hunt["until"]
        at_its_looks = hunt["chosen"] is not None and bred.asked_in(hunt)
        if at_its_looks and (bred.made_in(hunt) or same_day):
            return hunt
    return None


def _new_hunt(
    store: Store,
    ground: Ground,
    families: tuple[str, ...] | None,
    until: str | None,
    cut: pd.Timestamp,
    state: str,
) -> int:
    return store.new_hunt(
        ground=ground.name,
        families=json.dumps(families),
        until=until,
        cut=f"{cut:%Y-%m-%d}",
        split_markets=int(ground.split_markets),
        night=0,
        made=datetime.now().isoformat(timespec="minutes"),
        state=state,
    )


def hunt_for_more(store: Store, ground: Ground, cut: pd.Timestamp) -> int:
    """The hunt that one more idea goes into; a new one waits until `start` lets it work.

    Else each of 15 ideas added one by one would be a hunt, and its best would get a second look.
    """
    for hunt in store.hunts():
        if hunt["ground"] == ground.name and hunt["state"] != DONE and hunt["chosen"] is None:
            return hunt["hunt"]
    return _new_hunt(store, ground, None, None, cut, STOPPED)
