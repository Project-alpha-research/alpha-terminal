"""The text of a paper for the research agent, and the owner's yes that lets it leave this Mac.

Why it is built this way: RD-Agent's report reader sends the text to the model provider, so the
first call for a file only says what would go there. The yes is a code made from the file's content
and the number of jobs that have had it: the assistant cannot carry it over to another file or to a
second job, and a changed file asks again. Only a job that is not finished goes on with its own old
code, because its text was sent already. The file is read once, so the text and the code belong to
the same content. The path is stored nowhere.
"""

from __future__ import annotations

import hashlib
import io
import os
import zlib
from dataclasses import dataclass
from pathlib import Path

from alpha_terminal.research import agent_files as files
from alpha_terminal.research.agent_files import AgentError, read_json
from alpha_terminal.text import cut

FILE = "paper.txt"  # what `paper.py` in the worker reads
EMPTY = "paper-empty"  # written there when the reader finds no factor
MOST_BYTES = 30_000_000
MOST_CHARS = 120_000  # about 30,000 tokens; the reader sends the text about three times
FEWEST_CHARS = 500
CODE_CHARS = 8
NAME_CHARS = 80
# What pypdf raises on a damaged file beside its own errors: it follows whatever the file says.
DAMAGED = (ArithmeticError, AssertionError, AttributeError, LookupError, NotImplementedError)
DAMAGED += (RecursionError, TypeError, ValueError, zlib.error)


@dataclass(frozen=True)
class Paper:
    name: str
    pages: int  # 0 for a text file
    text: str  # at most MOST_CHARS characters
    sha256: str  # of the file, not of the text
    left_out: int  # the characters after them


def read_paper(path: str | Path) -> Paper:
    """The text of a .pdf or .txt file; an AgentError with one sentence when it has none to give."""
    if not isinstance(path, str | Path):
        raise AgentError('Give the paper as a path: paper="~/Downloads/paper.pdf".')
    # Not `Path.expanduser`: it raises for the home folder of somebody who does not exist.
    found = Path(os.path.expanduser(path))
    kind = found.suffix.lower()
    if kind not in (".pdf", ".txt"):
        raise AgentError(f"The paper must end in .pdf or .txt; {found.name} does not.")
    content = _content(found)
    pages, text = _pdf_text(found.name, content) if kind == ".pdf" else (0, _plain(found, content))
    # A PDF can name half a character, which no file can hold.
    text = text.encode("utf-8", "replace").decode("utf-8").strip()
    if len(text) < FEWEST_CHARS:
        if kind == ".pdf":
            raise AgentError(
                "This PDF holds almost no text; its pages may be pictures. Give a file with text "
                "in it."
            )
        raise AgentError("This file holds almost no text. Give a file with text in it.")
    sha256 = hashlib.sha256(content).hexdigest()
    return Paper(found.name, pages, text[:MOST_CHARS], sha256, max(0, len(text) - MOST_CHARS))


def _content(path: Path) -> bytes:
    try:
        if not path.is_file():
            raise AgentError(f"There is no file {path}.")
        if path.stat().st_size > MOST_BYTES:
            raise AgentError(f"{path.name} is larger than 30 MB. Give a smaller file.")
        return path.read_bytes()
    except OSError as error:
        raise AgentError(f"{path.name} cannot be opened: {error.strerror}.") from error


def _plain(path: Path, content: bytes) -> str:
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise AgentError(f"{path.name} is not UTF-8 text. Save it as UTF-8 text first.") from error


def _pdf_text(name: str, content: bytes) -> tuple[int, str]:
    # Imported here, because the terminal's start imports the agent and seldom reads a paper.
    from pypdf import PdfReader
    from pypdf.errors import DependencyError, FileNotDecryptedError, PyPdfError

    try:
        pages = [page.extract_text() for page in PdfReader(io.BytesIO(content)).pages]
    except (FileNotDecryptedError, DependencyError) as error:
        raise AgentError(f"{name} needs a password. Give a copy that opens without one.") from error
    except (PyPdfError, *DAMAGED) as error:
        raise AgentError(f"{name} is damaged and cannot be read. Give another copy.") from error
    return len(pages), "\n\n".join(pages)


def _jobs_with(paper: Paper) -> int:
    jobs = (files.root() / "jobs").glob("*/job.json")
    return sum(read_json(job).get("paper") == paper.sha256 for job in jobs)


def _code(paper: Paper) -> str:
    """The code that starts a new job with this file now; each new job with it makes another one."""
    if not (count := _jobs_with(paper)):
        return paper.sha256[:CODE_CHARS]
    return hashlib.sha256(f"{paper.sha256}:{count}".encode()).hexdigest()[:CODE_CHARS]


def is_yes(paper: Paper, code: object, unfinished: Path | None) -> bool:
    """Whether `code` is a yes for a new job, or the one that started the job `unfinished`."""
    codes = {_code(paper)}
    if unfinished:
        kept = read_json(unfinished / "job.json").get("paper_file", {})
        # A job from before the code was kept was started with the first digits.
        codes.add(kept.get("code", paper.sha256[:CODE_CHARS]))
    return isinstance(code, str) and code.strip().lower() in codes


def ask(paper: Paper) -> str:
    """What would be sent and how the owner says yes; nothing has started when this is told."""
    size = f"{len(paper.text) + paper.left_out:,} characters"
    about = (
        f"{cut(paper.name, NAME_CHARS)} ({', '.join(filter(None, [_pages(paper.pages), size]))})"
    )
    if _jobs_with(paper):
        said = f"{about} was given to an earlier job, and a yes counts for one start only."
    else:
        said = f"{about} has not been sent anywhere."
    said += " Its text would go to the model provider of the research agent."
    if paper.left_out:
        said += (
            f" Only the first {MOST_CHARS:,} characters would go, not the last {paper.left_out:,}."
        )
    return (
        f"{said} Ask the owner about this file. After a yes: "
        f'agent.start(..., paper="...", paper_yes="{_code(paper)}")'
    )


def facts_of(paper: Paper) -> dict:
    """What `job.json` keeps beside the hash; asked before the job exists, for the code's sake."""
    return {
        "name": paper.name,
        "pages": paper.pages,
        "characters": len(paper.text),
        "left_out": paper.left_out,
        "code": _code(paper),
    }


def report_line(job: Path) -> str:
    """What the report says of the job's paper; "" for a job without one."""
    about = read_json(job / "job.json").get("paper_file")
    if not about:
        return ""
    name, pages = cut(about["name"], NAME_CHARS), _pages(about["pages"])
    empty = (job / EMPTY).exists()
    if empty:
        said = [
            f"The reader found no factor in {name} that daily prices can make. The rounds follow "
            "the theme alone."
        ]
    else:
        said = [f"First round from {name}{f' ({pages})' if pages else ''}."]
    if about["left_out"]:
        said.append(f"The last {about['left_out']:,} characters were not read.")
    if not empty:  # else no factor comes from the paper, and the sentence would be wrong
        said.append(
            "The factors are RD-Agent's reading of the paper; compare the formula in the report "
            "with the paper."
        )
    return " ".join(said)


def _pages(count: int) -> str:
    return f"{count} page{'' if count == 1 else 's'}" if count else ""
