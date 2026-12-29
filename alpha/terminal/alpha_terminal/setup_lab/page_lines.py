"""The tables and the notes of a setup as a Notebook page shows them.

Why it is built this way: `report.py` prints for the assistant, in short codes such as `h=5`, and
the owner reads the page. The page of a saved setup and the page with its charts show the same
figures, so both take them from here. A note is reworded and not written anew, because a ledger row
keeps only the printed note. This stands beside `report.py` and not with the pages in `reports`: a
page there imports this package, and this package draws a page too.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from alpha_terminal.notebook import Line
from alpha_terminal.reports.words import SPLIT_NOTE
from alpha_terminal.setup_lab.report import count_bars, percent
from alpha_terminal.text import table

# The three forms in which `facts.horizon_facts` names a horizon.
_ABOUT = re.compile(r"h=(\d+): ")
_SHARE = re.compile(r"h=(\d+) (?=\d+%)")
_TOO_RECENT = re.compile(r"(\d+) (match|matches) too recent for h=(\d+)")


def plain_note(note: str) -> str:
    """A printed note with the number of bars in words; any other note as it is."""
    if found := _TOO_RECENT.fullmatch(note):
        count, word, bars = found.groups()
        verb = "is" if word == "match" else "are"
        return f"{count} {word} {verb} too recent for {count_bars(int(bars))}"
    if note.startswith("Share of the days"):
        return _SHARE.sub(lambda found: f"held {count_bars(int(found[1]))} ", note)
    return _ABOUT.sub(lambda found: f"After {count_bars(int(found[1]))}: ", note, count=1)


def _range(row: Mapping) -> str:
    return "none" if row["range"] is None else " to ".join(percent(end) for end in row["range"])


def _gains(row: Mapping) -> str:
    return "none" if row["share_gain"] is None else f"{row['share_gain']:.0%}"


def _part(part: Mapping) -> str:
    return f"{percent(part['mean'])} ({part['n']} match{'' if part['n'] == 1 else 'es'})"


def setup_tables(horizons: Mapping[int | str, Mapping], size: int = 16) -> list[Line]:
    """The returns and the split reading of each horizon; `size` is the font size of the tables."""
    # The ledger sorts its keys as text (1, 10, 20, 3, 5).
    rows = sorted(horizons.items(), key=lambda item: int(item[0]))
    returns = [
        ["Bars held", "Matches", "Mean", "Median", "Random dates", "Difference", "95% range"]
        + ["Gains"],
        *(
            [str(h), str(r["n"]), percent(r["mean"]), percent(r["median"])]
            + [percent(r["random_mean"]), percent(r["diff"]), _range(r), _gains(r)]
            for h, r in rows
        ),
    ]
    split = [
        ["Split reading", "Earlier part", "Recent part"],
        *([count_bars(int(h)), _part(r["earlier"]), _part(r["recent"])] for h, r in rows),
    ]
    return [
        Line(table(returns), size, mono=True),
        Line(SPLIT_NOTE),
        Line(table(split), size, mono=True),
    ]
