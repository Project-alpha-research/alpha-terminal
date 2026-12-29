"""Published formulas as ideas of the hunt, worked out in the lab: Qlib's 158 and Alpha101.

Each formula is one number a market and day, made by Qlib's own code (`Alpha158`), or by a copied
file for those that Kakushadze published in 2015: 71 of the 101, because the file leaves out those
that need an industry. Many of these rank by the price itself, which knows later splits; the lab
finds them, and they are left out by name.

A formula gives a ranking with its highest or its lowest third, held 5, 20 or 60 days. The terminal
never loads Qlib: the lab program `hunt_features` answers with tables, and the tables of the search
stand in one file until the second looks are chosen, so that a step that was killed does not start
them again. The name of the file holds the hash of the bars, so bars that changed are asked for
again.

The reasons are by the front of the name, one sentence for a family. They are what such a number is
said to show; nobody wrote a reason for each one.
"""

from __future__ import annotations

import hashlib
import io
import re
from collections.abc import Callable, Iterator, Sequence
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from alpha_terminal.files import write_whole
from alpha_terminal.hunt.reading import HOLDS
from alpha_terminal.hunt.signals import NONE, SIDES, Scores
from alpha_terminal.hunt.store import Idea
from alpha_terminal.lab import LAB_FOLDER, LabError, run_lab

MAKER, MIN_MARKETS = "known formulas", 60
PROGRAM = "hunt_features"
type Ask = Callable[[object, Sequence[str]], list[np.ndarray]]
_FIELDS = ("open", "high", "low", "close", "volume")
_NAMES_LIMIT, _TABLES_LIMIT = 120, 3600  # seconds
_PUBLISHED = "published 2015"
_FILE_2015 = LAB_FOLDER / "vendor" / "methods" / "alpha101" / "alpha101.py"
# Each family: the fronts of its names, and one sentence.
_FAMILIES = {
    "bar shape": (
        ("KMID", "KLEN", "KUP", "KLOW", "KSFT", "OPEN", "HIGH", "LOW", "VWAP"),
        "Where a day closes within its range is said to show who was in a hurry.",
    ),
    "price against its past": (
        ("ROC", "MA", "MAX", "MIN", "QTLU", "QTLD", "RANK", "RSV"),
        "A price far from its past is said to go on, or to come back when it went too far.",
    ),
    "slope": (
        ("BETA", "RSQR", "RESI"),
        "A steady rise draws less attention than a jump, so it is said to go on for longer.",
    ),
    "wildness": (
        ("STD",),
        "Many pay too much for wild markets, so calm ones are said to be cheap.",
    ),
    "time of the high and low": (
        ("IMAX", "IMIN", "IMXD"),
        "A fresh high is said to be bought slowly, because people wait for the old price.",
    ),
    "price with volume": (
        ("CORR", "CORD"),
        "A rise on more and more volume is said to be a crowd at its end.",
    ),
    "share of up days": (
        ("CNTP", "CNTN", "CNTD", "SUMP", "SUMN", "SUMD"),
        "Many small gains are said to be noticed late, and many small losses too.",
    ),
    _PUBLISHED: (
        ("alpha",),
        "One of the 101 formulas of Kakushadze, without a reason given.",
    ),
    "volume formulas": (
        ("VMA", "VSTD", "WVMA", "VSUMP", "VSUMN", "VSUMD"),
        "Volume that changes is said to show new buyers or tired ones.",
    ),
}
FAMILIES = tuple(_FAMILIES)


def family_of(name: str) -> tuple[str, str]:
    """The family of a formula and its sentence, by the letters before the number of days."""
    front = name.rstrip("0123456789")
    for family, (fronts, why) in _FAMILIES.items():
        if front in fronts:
            return family, why
    raise LabError(f"The installed Qlib has a formula {name} that the hunt does not know.")


@cache
def _asked() -> tuple[tuple[str, ...], tuple[str, ...]]:
    answer = run_lab(PROGRAM, {}, _NAMES_LIMIT)
    return tuple(answer["names"]), tuple(answer["prices"])


def names() -> tuple[str, ...]:
    """All names, those of Qlib first; the lab knows a formula by its place in this list."""
    return _asked()[0]


def in_use() -> list[str]:
    """The names that become ideas: all but those that rank by the price itself."""
    every, prices = _asked()
    return [name for name in every if name not in prices]


@cache
def _functions_in(path: Path) -> int:
    return len(re.findall(r"^    def alpha\d+\(", path.read_text(encoding="utf-8"), re.MULTILINE))


def count_2015() -> str:
    """How many formulas the copied file holds, with a space behind; nothing without the file.

    The file is read as a text: to ask the lab would start its program for one number.
    """
    try:
        return f"{_functions_in(_FILE_2015)} "
    except OSError:
        return ""


def said(markets: int) -> str:
    """A sentence on what is left out here, or nothing."""
    if markets < MIN_MARKETS:
        return (
            f"The known formulas are left out: they need {MIN_MARKETS} markets, and here are "
            f"{markets}."
        )
    try:
        prices = _asked()[1]
    except LabError as error:
        return f"The known formulas are left out. {error}"
    if not prices:
        return ""
    return (
        f"{len(prices)} known {'formula is' if len(prices) == 1 else 'formulas are'} left out: a "
        f"ranking by the price itself knows later splits. Left out: {', '.join(prices)}."
    )


def needs(markets: int) -> str:
    """What the map says of the formulas on a ground of too few markets, or nothing."""
    return f"only with {MIN_MARKETS} markets or more" if markets < MIN_MARKETS else ""


def _code(name: str, side: str) -> str:
    return (
        "from alpha_terminal.hunt.formulas import table\n\n\n"
        "def factor(p):\n"
        f'    return table(p, "{name}", "{side}")\n'
    )


def formula_ideas(ground: object, view: pd.DataFrame) -> Iterator[Idea]:
    if len(ground.symbols()) < MIN_MARKETS:
        return
    try:
        kept = in_use()
    except LabError:
        return  # `said` tells it, and the hunt goes on with the other makers
    for name in kept:
        family, why = family_of(name)
        for side, hold in product(SIDES, HOLDS):
            yield Idea(
                name=f"{name}, {side}est third, {hold} days",
                kind="rank",
                body=f"{name}|{side}\n{_code(name, side)}",
                ground=ground.name,
                family=family,
                hold=hold,
                against=ground.against["rank"],
                cost=ground.cost,
                why=why if family == _PUBLISHED else f"{why} A published formula of Qlib.",
                other_side=NONE,
                maker=MAKER,
            )


def _hash(panel: object) -> str:
    digest = hashlib.sha256("|".join(map(str, panel.close.columns)).encode())
    digest.update(panel.close.index.to_numpy().astype("datetime64[s]").tobytes())
    for field in _FIELDS:
        digest.update(getattr(panel, field).to_numpy(dtype=float).tobytes())
    return digest.hexdigest()[:12]


def _ask(panel: object, wanted: Sequence[str]) -> list[np.ndarray]:
    bars = {name: getattr(panel, name).to_numpy(dtype=float) for name in _FIELDS}
    numbers = [names().index(name) for name in wanted]
    answer = run_lab(PROGRAM, {"bars": bars, "numbers": numbers}, _TABLES_LIMIT)
    return [block[:, :, at] for block in answer["blocks"] for at in range(block.shape[2])]


class Tables:
    """The tables of one part, each asked from the lab once.

    With `file`, all tables that are asked for stay in that file and only the one in use is read
    from it; without it they stay in memory. `ask` puts the question to the lab.
    """

    def __init__(self, panel: object, file: Path | None = None, ask: Ask = _ask) -> None:
        self.panel, self._ask = panel, ask
        self._held: dict[str, np.ndarray] = {}
        self._file = file.with_name(f"{file.stem}-{_hash(panel)}.npz") if file else None

    def _there(self, name: str) -> bool:
        if name in self._held:
            return True
        if self._file is None or not self._file.exists():
            return False
        with np.load(self._file, allow_pickle=False) as kept:
            return name in kept.files

    def want(self, wanted: Sequence[str]) -> None:
        """Ask the lab once for all of these that are not here yet."""
        missing = [name for name in dict.fromkeys(wanted) if not self._there(name)]
        if not missing:
            return
        found = dict(zip(missing, self._ask(self.panel, missing), strict=True))
        if self._file is None:
            self._held |= found
            return
        packed = io.BytesIO()
        np.savez(packed, **found)
        write_whole(self._file, packed.getvalue())

    def only(self, wanted: Sequence[str]) -> None:
        """The same, and forget the others: many tables of many markets do not fit in memory."""
        self._held = {name: table for name, table in self._held.items() if name in wanted}
        self.want(wanted)

    def of(self, name: str) -> pd.DataFrame:
        self.want([name])
        values = self._held.get(name)
        if values is None:
            with np.load(self._file, allow_pickle=False) as kept:
                values = kept[name]
        close = self.panel.close
        found = pd.DataFrame(values.astype(float), index=close.index, columns=close.columns)
        return found.replace([np.inf, -np.inf], np.nan)


def tables_of(scores: Scores, file: Path | None = None) -> Tables:
    """The tables that belong to these scores; the first call says where they are kept."""
    if MAKER not in scores.kept:
        scores.kept[MAKER] = Tables(scores.panel, file)
    return scores.kept[MAKER]


def formula_of(idea: object) -> str:
    return idea.body.partition("\n")[0].partition("|")[0]


def idea_table(idea: object, scores: Scores) -> pd.DataFrame:
    name, _, side = idea.body.partition("\n")[0].partition("|")
    found = tables_of(scores).of(name)
    return found if side == "high" else -found


def table(panel: object, name: str, side: str) -> pd.DataFrame:
    """The value of one formula for `panel_test`; the lab works it out, about half a minute."""
    found = Tables(panel).of(name)
    return found if side == "high" else -found
