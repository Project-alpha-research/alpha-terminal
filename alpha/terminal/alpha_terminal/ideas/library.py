"""The seed library: records of published ideas, and the Markdown page written from each.

Why it is built this way: the records are data that ships with the product, read with pydantic
(`extra="forbid"`) so a misspelt key or a bad value is a bug found at once, never a silent gap.
A record is a starting map and tests nothing by itself, so this module reads files and writes text
only. A record may carry code in a `[run]` table; here that code is parsed and never run (`find.py`
runs it, by name). The `seed-library` command puts the pages in the strategy workspace, which is the
one place both the IDE's file tree and the assistant's `read_workspace_file` can see. A private
record has the same shape but stands on the owner's shelf (`shelf.py`), never in these folders.
"""

from __future__ import annotations

import ast
import re
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationError,
    field_validator,
    model_validator,
)

from alpha_terminal.text import alike, near_names

LIBRARY_DIR = Path(__file__).parent / "library"
PUBLISHED_DIR = LIBRARY_DIR / "published"
IMPORTED_DIR = LIBRARY_DIR / "imported"

_ID = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
_CAN_TEST = ("yes", "partly", "no", "unknown")
_TIERS = ("checked", "imported", "all")


class LibraryError(RuntimeError):
    """A library record is not valid, or no record has the name asked for."""


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def _id_shape(value: str) -> str:
    if not _ID.fullmatch(value):
        raise ValueError("the id must be lower-case words joined by hyphens")
    return value


# Strict, so that a whole number stays one: a rule may use its version as a count of bars.
Version = StrictInt | StrictFloat | StrictStr
PageId = Annotated[str, AfterValidator(_id_shape)]


class Source(Frozen):
    authors: str
    year: int | None = None
    title: str
    venue: str
    url: str


class ImportedFacts(Frozen):
    project: str
    release: str
    source_id: str
    acronym: str
    category: str
    data_category: str
    predicted_sign: Literal[-1, 1] | None
    sample_start: int | None
    sample_end: int | None


class Run(Frozen):
    """How a record is run: its exact rule, the tool that runs it, and the code that tool takes."""

    rule: str
    differs: str
    run_with: Literal["setup_lab", "panel_test", "sweep"]
    code: str
    data_held: Literal["yes", "partly", "no"]
    data_note: str
    markets: list[str] = []
    warmup: int = Field(default=0, ge=0)
    horizon: int | None = Field(default=None, ge=1)
    family: Literal["trend", "ranking", "setups", "calendar"] | None = None
    # Read side by side: the rule is called as `rule(df, version=...)`. The first is the default,
    # so it is the first line of the table and the last one to be left out.
    versions: list[Version] = []

    @model_validator(mode="after")
    def _code_has_what_its_tool_takes(self) -> Run:
        try:
            tree = ast.parse(self.code)
        except (SyntaxError, ValueError) as error:
            raise ValueError(f"its code does not parse: {error}") from None
        if self.versions and self.run_with != "setup_lab":
            raise ValueError("only a setup_lab record has versions")
        if self.run_with == "sweep":
            if not _assigns(tree, "trades"):
                raise ValueError("its code must assign the name trades, because sweep reads it")
            return self
        name = {"setup_lab": "rule", "panel_test": "factor"}[self.run_with]
        found = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
        if not found:
            raise ValueError(
                f"its code must define a function named {name}, because {self.run_with} calls it"
            )
        taken = {argument.arg for argument in (*found[-1].args.args, *found[-1].args.kwonlyargs)}
        if self.versions and "version" not in taken:
            raise ValueError("its rule must have an argument version, because it lists versions")
        return self


def _script_level(node: ast.AST) -> Iterator[ast.AST]:
    # A name set inside a function or a class never reaches the script, so those are not entered.
    for child in ast.iter_child_nodes(node):
        if not isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            yield child
            yield from _script_level(child)


def _assigns(tree: ast.Module, name: str) -> bool:
    return any(
        isinstance(part, ast.Name) and part.id == name and isinstance(part.ctx, ast.Store)
        for node in _script_level(tree)
        if isinstance(node, ast.Assign)
        for target in node.targets
        for part in ast.walk(target)
    )


class Record(Frozen):
    id: PageId
    name: str
    source: Source
    year_published: int | None = None
    market: Literal["us-equities", "crypto", "futures", "multi"]
    idea: str
    mechanism_claimed: str
    data_needed: list[str]
    direction: Literal["long", "short", "long-short", "n-a"]
    holding_clock: str
    decay_evidence: str
    can_test_today: str
    notes: str = ""
    tier: Literal["checked", "imported", "private"] = "checked"
    creator: str | None = None  # the id of a creator page of the shelf
    study: str | None = None  # the id of a study page of the shelf
    imported: ImportedFacts | None = None
    run: Run | None = None

    @field_validator("can_test_today")
    @classmethod
    def _can_test_word(cls, value: str) -> str:
        if not value.startswith(_CAN_TEST):
            raise ValueError("can_test_today must start with yes, partly, no or unknown")
        return value

    @model_validator(mode="after")
    def _tier_matches_its_parts(self) -> Record:
        if self.tier == "imported" and self.imported is None:
            raise ValueError("an imported record needs an [imported] table")
        if self.tier != "imported" and self.imported is not None:
            raise ValueError(f"a {self.tier} record has no [imported] table")
        if self.tier != "private" and (self.creator or self.study):
            raise ValueError("only a private record names a creator or a study")
        if self.tier == "checked" and self.year_published is None:
            raise ValueError("a checked record states year_published")
        return self


def _load_file(path: Path) -> Record:
    try:
        record = Record.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    except (tomllib.TOMLDecodeError, ValidationError, OSError) as error:
        raise LibraryError(f"The library record {path.name} is not valid: {error}") from error
    if record.id != path.stem:
        raise LibraryError(
            f"The library record {path.name} is not valid: "
            f"its id {record.id} must be the file name."
        )
    if record.tier == "private":
        raise LibraryError(
            f"The library record {path.name} is not valid: "
            "a private record belongs on the shelf, not in the public library."
        )
    return record


def _files(tier: str) -> list[Path]:
    if tier not in _TIERS:
        raise LibraryError(f"The library has no tier named {tier}. Use checked, imported or all.")
    folders: list[Path] = []
    if tier in ("checked", "all"):
        folders.append(PUBLISHED_DIR)
    if tier in ("imported", "all") and IMPORTED_DIR.is_dir():
        folders += sorted(p for p in IMPORTED_DIR.iterdir() if p.is_dir())
    return [p for folder in folders for p in sorted(folder.glob("*.toml"))]


def load_records(tier: str = "checked") -> list[Record]:
    """The records of one tier ("checked", "imported" or "all"), sorted by id."""
    return sorted((_load_file(p) for p in _files(tier)), key=lambda r: r.id)


def library_ids() -> set[str]:
    """The id of every library record, from the file names: no file is read."""
    return {p.stem for p in _files("all")}


def find_record(record_id: str) -> Record:
    """The record of that id or name; an exact id wins, and a shared name lists the ids."""
    records = load_records("all")
    if exact := next((r for r in records if r.id == record_id), None):
        return exact
    wanted = alike(record_id)
    found = [r for r in records if wanted in (alike(r.id), alike(r.name))]
    if len(found) == 1:
        return found[0]
    if found:
        ids = ", ".join(r.id for r in found)
        raise LibraryError(f"Several library records are named {record_id}. Use an id: {ids}.")
    near = near_names(record_id, {name: r.name for r in records for name in (r.id, r.name)})
    more = f"Near names: {', '.join(near)}." if near else "Use find_ideas to search."
    raise LibraryError(f"No library record named {record_id}. {more}")


DATA_NOTE = "ALPHA's note on data:"
_TIER_WORDS = {
    "checked": "Checked by hand against its source.",
    "imported": "Taken from a list, not checked by hand.",
    "private": "From your own shelf.",
}
# The words of earlier pages. Pages in the owner's workspace still hold them (`earlier_pages`).
_OLD_TIER_WORDS = {
    "checked": "Tier: hand-checked.",
    "imported": "Tier: imported, not hand-checked.",
    "private": "Tier: private, from your own shelf.",
}
_OLD_DATA_NOTE = "ALPHA's note on data (old pipeline, before LSE):"
_OLD_LSE_LINE = (
    "With LSE data: about 10 years of bars, today's names only (survivors only), "
    "split-adjusted; no split or dividend tables."
)
_OLD_LONG_LINE = (
    f"{_OLD_LSE_LINE} For 29 US names `import_long` has longer files, with splits and dividends."
)
_LSE_LINE = (
    f"{_OLD_LSE_LINE} For 29 US stocks and funds longer files are on this computer, with splits "
    "and dividends."
)
_OLD_STOCKS = "yes - daily bars for US stocks are held (Yahoo and Alpaca snapshots)."
# The notes of the records that named a store from before LSE; their old pages still hold them.
_OLD_NOTES = {
    "52-week-high": _OLD_STOCKS,
    "betting-against-beta": f"{_OLD_STOCKS} Beta is computed from daily bars.",
    "cross-sectional-momentum": f"{_OLD_STOCKS} The universe size and delisted names matter.",
    "crypto-momentum": "yes - crypto daily bars are held for the coins in the stored panel.",
    "crypto-size": (
        "partly - Bybit and Binance bars are held for a subset of coins; market values may need to "
        "be added."
    ),
    "high-volume-premium": _OLD_STOCKS,
    "idiosyncratic-volatility": _OLD_STOCKS,
    "low-volatility": _OLD_STOCKS,
    "max-daily-return": _OLD_STOCKS,
    "perpetual-funding-carry": (
        "yes - Binance and Bybit funding rates and Bybit open interest are held; costs and margin "
        "are not modelled."
    ),
    "short-term-reversal": _OLD_STOCKS,
}
_START = (
    "## Start a test from it\n\n"
    "Write a script whose first line is `# run: SYMBOL 1d` and test the idea above. "
    "This page is a starting map, not evidence."
)


def library_page(record: Record) -> str:
    """The Markdown page for one record: its fields in plain words, then how to start a test."""
    run = _run_lines(record, record.run) if record.run is not None else []
    return _page(record, _can_test(record.can_test_today), _TIER_WORDS[record.tier], _LSE_LINE, run)


def _page(record: Record, data_line: str, tier: str, lse_line: str, run: list[str]) -> str:
    """The page with these words for the lines that were worded in another way before."""
    source = record.source
    year = source.year if source.year is not None else "year not stated"
    parts = [
        f"# {record.name}",
        f"Idea: {record.idea}",
        f"Why it is said to work: {record.mechanism_claimed}",
        f"Data needed: {', '.join(record.data_needed)}",
        f"Direction: {record.direction}",
        f"Holding: {record.holding_clock}",
        f"What later work found: {record.decay_evidence}",
        data_line,
    ]
    if record.notes:
        parts.append(f"Notes: {record.notes}")
    parts.append(f"Source: {source.authors} ({year}), {source.title}, {source.venue}, {source.url}")
    parts.append(tier)
    if record.creator:
        parts.append(f"From the teacher: {record.creator} (alpha-shelf/creators)")
    if record.study:
        parts.append(f"You studied this before: {record.study} (alpha-shelf/studies)")
    if record.imported is not None:
        parts.append(_attribution(record.imported))
    return "\n\n".join([*parts, lse_line, *run, _START]) + "\n"


def _can_test(note: str) -> str:
    """The answer first, then what the note says of the data."""
    if found := re.fullmatch(r"(yes|partly|no|unknown)\b\W*(.*)", note, re.DOTALL):
        word, rest = found.groups()
        word = "not known" if word == "unknown" else word
        note = f"{word}. {rest[:1].upper()}{rest[1:]}".rstrip()
    return f"Can it be tested here: {note}"


def earlier_pages(record: Record) -> tuple[str, ...]:
    """The texts a page of this record can hold from before the command kept hashes."""
    note = f"{_OLD_DATA_NOTE} {_OLD_NOTES.get(record.id, record.can_test_today)}"
    runs = ([], _old_run_lines(record.id, record.run) if record.run is not None else [])
    return tuple(
        _page(record, note, _OLD_TIER_WORDS[record.tier], line, run)
        for run in runs
        for line in (_OLD_LSE_LINE, _OLD_LONG_LINE)
    )


def _rule_lines(run: Run) -> list[str]:
    return [
        "## Run it",
        f"Rule: {run.rule}",
        f"What differs from the source: {run.differs}",
        f"Data held: {run.data_held}. {run.data_note}",
    ]


def _run_lines(record: Record, run: Run) -> list[str]:
    where = "idea of my shelf" if record.tier == "private" else "library idea"
    return [
        *_rule_lines(run),
        *([f"Kind of idea: {run.family}"] if run.family else []),
        *([f"Versions: {', '.join(map(str, run.versions))}"] if run.versions else []),
        f'To test it, say: "Test the {where} {record.name}."',
        "For the assistant:\nfrom alpha_terminal.ideas.find import run_idea; "
        f'print(run_idea("{record.id}"))',
    ]


def _old_run_lines(record_id: str, run: Run) -> list[str]:
    """Those pages had no line for a family or for versions."""
    return [
        *_rule_lines(run),
        "In run_python: `from alpha_terminal.ideas.find import run_idea`, then "
        f'`print(run_idea("{record_id}"))`',
    ]


def _attribution(facts: ImportedFacts) -> str:
    return (
        f"Facts from the signal table of {facts.project} (Chen and Zimmermann, "
        f"openassetpricing.com), release {facts.release}, licence CC BY 4.0."
    )
