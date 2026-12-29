"""The name of the idea that a run belongs to, for the texts on what was tried on a market.

Why it is built this way: the owner's own name comes first, then the name that the page of the
script has in the Notebook, so that the text and the list of pages say the same. The digits of a
script say nothing to a reader, so they stand alone only when nothing else is known. Two scripts can
have one name; they are two ideas, so each then shows its digits too.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence

from alpha_terminal.reports.ideas import group_ideas, idea_of, said_name
from alpha_terminal.reports.words import kind_words

NO_SCRIPT = "script-unknown"


class RunNames:
    def __init__(
        self,
        rows: Sequence[Mapping],
        cards: Sequence,
        saved: Sequence[Mapping],
        tried: Mapping[int, str],
    ) -> None:
        """`rows` is the whole ledger, `cards` and `saved` hold the owner's ideas, and `tried` is
        what `tried_names` gives."""
        self._by_run = {run: one.name for one in cards for run in one.runs} | {
            idea["run"]: idea["name"] for idea in saved if idea["run"] is not None
        }
        scripts: dict[str, list[str]] = {}
        # The run of a saved idea is a row of the ledger, so its script is known from there.
        for row in rows:
            name = self._by_run.get(row["run_index"])
            if name and idea_of(row) != NO_SCRIPT:
                scripts.setdefault(idea_of(row), []).append(name)
        own = {key: " / ".join(dict.fromkeys(names)) for key, names in scripts.items()}
        pages = {
            key: name
            for key, group in group_ideas(rows).items()
            if key.startswith("script-")
            and key not in own
            and key != NO_SCRIPT
            and (name := said_name(group, tried))
        }
        shared = Counter([*own.values(), *pages.values()])
        self._by_script = own | {
            key: f"{name} ({key})" if shared[name] > 1 else name for key, name in pages.items()
        }

    def of(self, row: Mapping) -> str:
        script = idea_of(row)
        if script != NO_SCRIPT:
            return self._by_script.get(script, script)
        run = row["run_index"]
        return self._by_run.get(run, f"{kind_words(row.get('kind'))} run {run}")
