"""`hunt.pick`: an idea of the hunt goes on the private shelf and is followed on paper.

Any idea can be picked, also one without a second look; the text then says so. The shelf gets the
idea as a record with its reason and its code, so it stays when the store of the hunt is gone. The
follow is one line in the journal of `alpha_terminal.follow`. No order is sent, and nothing here
imports code that could send one.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from alpha_terminal.files import write_whole
from alpha_terminal.hunt import paper, summary
from alpha_terminal.hunt.account import account_lines
from alpha_terminal.hunt.makers import GROUNDS
from alpha_terminal.hunt.one_idea import find
from alpha_terminal.hunt.page import write_page
from alpha_terminal.hunt.published import WITH_CODE
from alpha_terminal.hunt.reading import days_a_year, part
from alpha_terminal.hunt.second import looked_series
from alpha_terminal.hunt.signals import code_of
from alpha_terminal.hunt.store import FOLLOWED, WAITING, Idea, Store, StoreError
from alpha_terminal.hunt.tried import FAILURES, idea_of
from alpha_terminal.ideas.library import Record, Run, Source
from alpha_terminal.ideas.shelf import load_shelf, shelf_dir
from alpha_terminal.journal import JournalError
from alpha_terminal.research.bars_store import BarsStoreError

SHOWN = 10
_PRIVATE = {"tier": "private"}  # a test looks for pages of the shelf by that line in this folder
NO_ORDER = "Paper only. No order is sent."
NO_LOOK = (
    "It had no second look, so nothing is known yet on years or markets that the search did not "
    "read."
)


def pick(number: int, name: str = "") -> str:
    """Follow an idea of the hunt on paper from its last day on, and keep it on the shelf.

    `name` is what the follow calls it; without one it keeps the name of the hunt.
    """
    try:
        store = Store()
        row = find(store, number)
        if isinstance(row, str):
            return row
        if row["state"] == WAITING or row["error"]:
            why = "Its code raised an error" if row["error"] else "The hunt has not read it yet"
            return f"Idea {row['number']} cannot be followed now. {why}: {row['name']}."
        there = paper.followed_now().get(row["number"])
        if there:
            return (
                f"Idea {row['number']} is followed on paper since {there['start']} as "
                f'"{there["name"]}". {NO_ORDER}'
            )
        return _pick(store, row, " ".join(name.split()) or row["name"])
    except (StoreError, BarsStoreError, JournalError, OSError) as error:
        return f"Nothing is followed. {error}"
    except FAILURES as error:
        return f"Nothing is followed. {type(error).__name__}: {error}."


def _pick(store: Store, row: dict, name: str) -> str:
    from alpha_terminal.follow.book import journal

    idea, ground = idea_of(row), GROUNDS[row["ground"]]
    panel = ground.load()
    slope = paper.slope_on_group(idea, panel)
    buys, holds = paper.names_now(idea, panel)
    account = account_lines(idea, panel)
    record = record_of(row, idea, name, panel)
    write_record(record)
    plan = paper.plan_of(idea, row["number"], name, panel, slope, _second_look(store, row, panel))
    # Another chat may have picked it while the bars were read; the first line stays.
    journal().add(lambda rows: [] if row["number"] in paper.followed_now(rows) else [plan])
    store.set_idea(row["number"], state=FOLLOWED)
    store.safe_copy()
    lines = [
        f'"{name}" (idea {row["number"]}) is followed on paper after {plan["start"]}. Each daily '
        "scan adds the new days, beside the same money in the whole group. "
        'Ask: "What do my followed ideas do?"',
        "" if pd.notna(row["look_p"]) else NO_LOOK,
        row["flag"],
        f"Your private shelf holds it as {record.id}, with its reason and its code.",
        _names("At the next open it buys", buys),
        _names("It holds now", holds),
        *account,
        NO_ORDER,
        write_page(store),
    ]
    return summary.whole(lines)


def _names(what: str, parts: pd.Series) -> str:
    if parts.empty:
        return f"{what}: nothing."
    shown = ", ".join(f"{name} {part * 100:.1f}%" for name, part in parts.head(SHOWN).items())
    more = f" and {len(parts) - SHOWN} more" if len(parts) > SHOWN else ""
    return f"{what} (part of the money): {shown}{more}."


def _second_look(store: Store, row: dict, panel: object) -> str | None:
    """The series of the second look, stored where the follow finds the past of an idea.

    A timing idea is followed less the group, so its past is given in the same way.
    """
    from alpha_terminal.engine.run_store import store_result

    if pd.isna(row["look_p"]):
        return None
    ground, cut = GROUNDS[row["ground"]], pd.Timestamp(store.hunt(row["hunt"])["cut"])
    series = looked_series(row["number"])
    series = series[series.index > cut]
    if row["against"] == "average" and len(series):
        idea = idea_of(row)
        looked = part(panel, "look", ground.split_markets, cut)
        group = paper.group_of(idea, looked).reindex(series.index).fillna(0.0)
        series = series - paper.slope_on_group(idea, looked) * group
    if series.empty:
        return None
    seconds = (series.index - pd.Timestamp(0)) // pd.Timedelta(seconds=1)
    return store_result(
        {
            "ts": seconds.tolist(),
            "returns": [float(value) for value in series],
            "bars_per_year": days_a_year(series.index),
        }
    )


# --- the shelf -------------------------------------------------------------------------------


def record_of(row: Mapping, idea: Idea, name: str, panel: object) -> Record:
    """The idea as a page of the private shelf. Its id holds a part of the key, so that a new
    store, which counts from 1 again, never writes over an old page."""
    ground, ranks = GROUNDS[idea.ground], idea.kind == "rank"
    traded = (panel.close * panel.volume).tail(20).mean()
    other = "" if ground.name == "stocks" else f' and asset_class="{ground.asset_class}"'
    return Record(
        id=f"hunt-{row['number']}-{idea.key[:6]}",
        name=name,
        source=Source(
            authors="ALPHA Terminal",
            title=f"idea {row['number']} of the edge hunt on {ground.name}",
            venue="private shelf",
            url="none",
        ),
        market=ground.library[0],
        idea=f"{idea.name}, on {ground.name}.",
        mechanism_claimed=idea.why,
        data_needed=["daily bars"],
        direction="long",
        holding_clock=f"{idea.hold} days",
        decay_evidence="No later work: it comes from the edge hunt. Paper days are the clean test.",
        can_test_today="yes: with the daily bars of the bars library",
        notes=summary.nobody_takes(idea.__dict__),
        **_PRIVATE,
        run=Run(
            rule=f"{idea.name}; {'the top third is bought' if ranks else 'each match is bought'}.",
            differs="The hunt read it on one part of the years and markets, and this reads all.",
            run_with="panel_test" if ranks else "setup_lab",
            code=code_of(idea),
            data_held="partly",
            data_note=(
                f"Found on {ground.name}. run_idea ranks stocks; for {ground.name} call panel_test "
                f"with this code{other}. Today's markets only."
                if ranks and other
                else "Today's markets only; those that went under are missing."
            ),
            markets=[] if ranks else [str(traded.idxmax())],
            warmup=int(_first_line(idea)[1]) if idea.maker in WITH_CODE else 0,
            horizon=idea.hold,
        ),
    )


def _first_line(idea: Idea) -> list[str]:
    return idea.body.partition("\n")[0].split("|")


def write_record(record: Record) -> None:
    """Put the page on the shelf, after the shelf itself has read it back from a folder aside."""
    raw = _toml(record.model_dump(exclude_none=True)).encode()
    with tempfile.TemporaryDirectory() as aside:
        file = Path(aside) / "ideas" / f"{record.id}.toml"
        file.parent.mkdir()
        file.write_bytes(raw)
        read = load_shelf(Path(aside))
        if read.ideas != [record]:
            raise OSError(f"The page for the shelf is not valid. {' '.join(read.problems)}")
    write_whole(shelf_dir() / "ideas" / file.name, raw)


def _toml(page: Mapping) -> str:
    """The page as TOML: the plain fields first, then one table for each group of fields."""

    def value(part: object) -> str:
        # A JSON text is a TOML text but for this one sign, which JSON leaves as it is.
        return json.dumps(part, ensure_ascii=False).replace("\x7f", "\\u007f")

    plain = [f"{key} = {value(part)}" for key, part in page.items() if not isinstance(part, dict)]
    tables = [
        "\n".join([f"\n[{key}]", *(f"{name} = {value(own)}" for name, own in part.items())])
        for key, part in page.items()
        if isinstance(part, dict)
    ]
    return "\n".join([*plain, *tables]) + "\n"
