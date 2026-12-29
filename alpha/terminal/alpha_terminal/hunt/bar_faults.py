"""The false price jumps and the holes in the bars a hunt read, kept with the hunt and said once.

Why they are kept: `status` and the page read no price, so each reading of a group for its ideas
leaves its faults beside its hunt. The rule and the words are those of `engine.data_flags`. Hunts
of one group read the same markets on other days, and bars are put right later, so only the newest
reading of a group is told. A hunt that has none, from before they were kept, says nothing.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime

from alpha_terminal.engine.data_flags import fault_lines, panel_faults
from alpha_terminal.hunt.grounds import GROUNDS
from alpha_terminal.hunt.store import Store


def keep_faults(store: Store, hunt: int, panel: object) -> None:
    """Keep the faults of the whole group, as it was read now."""
    found = {
        "read": datetime.now(UTC).isoformat(timespec="microseconds"),
        "markets": panel.close.shape[1],
        "faults": panel_faults(panel.close),
    }
    store.set_hunt(hunt, faults=json.dumps(found))


def group_lines(hunts: Sequence[dict], ground: str) -> list[str]:
    """The lines on the bars of one group, from its newest reading."""
    kept = [json.loads(h["faults"]) for h in hunts if h["ground"] == ground and h["faults"]]
    if not kept:
        return []
    newest = max(kept, key=lambda found: found["read"])
    names = not GROUNDS[ground].coins  # the names of the wide group of coins are not told
    return fault_lines(newest["faults"], newest["markets"], with_names=names)


def all_lines(hunts: Sequence[dict]) -> list[str]:
    """The lines on every group that was hunted, each with the name of its group."""
    return [
        f"{GROUNDS[ground].words.capitalize()}: {line}"
        for ground in dict.fromkeys(hunt["ground"] for hunt in hunts)
        for line in group_lines(hunts, ground)
    ]
