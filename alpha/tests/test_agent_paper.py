"""A paper for the research agent: its text, the owner's yes for that file, the job, the report.

The papers are made up, and no model, worker or real supervisor runs here.
"""

from __future__ import annotations

import ast
import hashlib
import io
import sys
from pathlib import Path

import pytest
from alpha_terminal.alpha_panel import load_tools
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.research import agent, agent_parts
from alpha_terminal.research import agent_files as files
from alpha_terminal.research.agent_files import AgentError
from alpha_terminal.research.agent_paper import read_paper
from alpha_terminal.research.agent_report import short_text, write_report
from pypdf import PdfReader, PdfWriter

WORKER = Path(__file__).resolve().parents[1] / "workers" / "rdagent"
LINE = "Factor: close today over close 252 days ago"
THEME = "momentum over a year"
READING = "The factors are RD-Agent's reading of the paper; compare the formula in the report"


def pdf_bytes(lines: int = 15) -> bytes:
    """One page with one Helvetica font and the same line again and again, written by hand."""
    shown = "".join(f"1 0 0 1 40 {760 - 14 * n} Tm ({LINE}) Tj " for n in range(lines))
    stream = f"BT /F1 12 Tf {shown}ET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        "/Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, places = "%PDF-1.4\n", []
    for number, body in enumerate(objects, start=1):
        places.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n"
    table = "".join(f"{place:010} 00000 n \n" for place in places)
    size = len(objects) + 1
    out += f"xref\n0 {size}\n0000000000 65535 f \n{table}"
    start = out.index("xref\n0 ")
    out += f"trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n"
    return out.encode()


@pytest.fixture
def launched(state: Path, monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """The agent is set up; each job that would start a supervisor is only noted down."""
    monkeypatch.setattr(files, "worker_python", lambda: Path(sys.executable))
    route = {"model": "m", "price_in": 1.0, "price_out": 1.0, "key_file": "/nowhere"}
    files.write_json(files.root() / "route.json", route)
    jobs: list[Path] = []
    monkeypatch.setattr(agent, "_launch", jobs.append)
    return jobs


@pytest.fixture
def paper(tmp_path: Path) -> Path:
    path = tmp_path / "paper.pdf"
    path.write_bytes(pdf_bytes())
    return path


def code_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:8]


def begin(path: Path, theme: str = THEME) -> Path:
    """Start with the owner's yes; the job that then is the newest one."""
    agent.start(theme, paper=str(path), paper_yes=code_of(path))
    return files.latest_job()


def end(job: Path, state: str = "stopped") -> None:
    files.write_json(job / "state.json", {"state": state, "run": 1, "reason": "x"})


# --- the text ---


def test_the_text_of_a_pdf_comes_out_with_its_name_pages_and_hash(paper, isolated_home) -> None:
    (isolated_home / "p.PDF").write_bytes(paper.read_bytes())
    found = read_paper("~/p.PDF")
    assert found.text.split("\n") == [LINE] * 15
    assert (found.name, found.pages, found.left_out) == ("p.PDF", 1, 0)
    assert found.sha256 == hashlib.sha256(paper.read_bytes()).hexdigest()


def test_the_pages_are_joined_with_an_empty_line(tmp_path) -> None:
    writer = PdfWriter()
    for _ in range(2):
        writer.append(PdfReader(io.BytesIO(pdf_bytes())))
    writer.write(tmp_path / "two.pdf")
    found = read_paper(tmp_path / "two.pdf")
    assert found.pages == 2
    assert found.text.count(f"{LINE}\n\n{LINE}") == 1


def locked_pdf() -> bytes:
    writer = PdfWriter()
    writer.append(PdfReader(io.BytesIO(pdf_bytes())))
    writer.encrypt("secret", algorithm="RC4-128")
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


@pytest.mark.parametrize(
    ("name", "content", "says"),
    [
        ("few.pdf", pdf_bytes(1), "This PDF holds almost no text; its pages may be pictures."),
        ("few.txt", b"short", "This file holds almost no text."),
        ("locked.pdf", locked_pdf(), "needs a password"),
        ("bad.pdf", b"%PDF-1.4\nnothing more", "is damaged"),
        ("empty.pdf", b"", "is damaged"),
        ("latin.txt", b"\xff\xe9" * 400, "is not UTF-8 text"),
        ("paper.docx", b"x" * 600, "must end in .pdf or .txt"),
        ("gone.pdf", None, "There is no file"),
        ("large.txt", b"x" * 30_000_001, "larger than 30 MB"),
    ],
)
def test_a_file_that_cannot_be_read_is_one_sentence_and_stores_nothing(
    launched, tmp_path, name, content, says
) -> None:
    if content is not None:
        (tmp_path / name).write_bytes(content)
    with pytest.raises(AgentError) as told:
        agent.start(THEME, paper=str(tmp_path / name))
    assert says in str(told.value) and "\n" not in str(told.value)
    assert files.latest_job() is None and launched == []


# --- the yes ---


def test_without_a_yes_nothing_starts_and_the_answer_holds_the_code(launched, paper) -> None:
    said = agent.start(THEME, paper=str(paper))
    size = len(LINE) * 15 + 14
    assert said == (
        f"paper.pdf (1 page, {size} characters) has not been sent anywhere. Its text would go to "
        "the model provider of the research agent. Ask the owner about this file. After a yes: "
        f'agent.start(..., paper="...", paper_yes="{code_of(paper)}")'
    )
    assert launched == []
    assert [path.name for path in files.root().iterdir()] == ["route.json"]


def test_with_the_code_the_job_starts_and_holds_the_text_but_not_the_path(launched, paper) -> None:
    said = agent.start(THEME, paper=str(paper), paper_yes=code_of(paper).upper())
    job = files.latest_job()
    assert launched == [job] and said.startswith("Started.")
    assert "First round from paper.pdf (1 page)." in said
    assert (job / "paper.txt").read_text() == "\n".join([LINE] * 15)
    facts = files.read_json(job / "job.json")
    assert facts["paper"] == hashlib.sha256(paper.read_bytes()).hexdigest()
    size = len(LINE) * 15 + 14
    about = {"name": "paper.pdf", "pages": 1, "characters": size, "left_out": 0}
    about["code"] = code_of(paper)
    assert facts["paper_file"] == about
    assert str(paper.parent) not in (job / "job.json").read_text()
    assert read_rows() == []


def test_a_yes_counts_for_this_content_only_and_for_one_job(launched, paper, tmp_path) -> None:
    code = code_of(paper)
    other = tmp_path / "other.pdf"
    other.write_bytes(pdf_bytes(16))
    asks = agent.start(THEME, paper=str(other))
    assert agent.start(THEME, paper=str(other), paper_yes=code) == asks
    paper.write_bytes(paper.read_bytes() + b"\n")
    assert "has not been sent anywhere" in agent.start(THEME, paper=str(paper), paper_yes=code)
    assert launched == []

    end(begin(paper), "finished")
    again = agent.start(THEME, paper=str(paper))
    assert "Ask the owner about this file." in again and code_of(paper) not in again
    assert "has not been sent anywhere" not in again  # an earlier job has sent it
    assert len(launched) == 1


def asked_code(path: Path) -> str:
    """The code that the question for this file prints now."""
    return agent.start(THEME, paper=str(path)).split('paper_yes="')[1].split('"')[0]


def test_only_the_whole_code_is_a_yes(launched, paper, tmp_path) -> None:
    other = tmp_path / "other.pdf"
    other.write_bytes(pdf_bytes(16))
    for wrong in (None, code_of(other), code_of(paper)[:7], True, "yes"):
        said = agent.start(THEME, paper=str(paper), paper_yes=wrong)
        assert f'paper_yes="{code_of(paper)}"' in said
    assert files.latest_job() is None and launched == []


def test_a_used_code_starts_no_second_job(launched, paper) -> None:
    old = code_of(paper)
    first = begin(paper)
    end(first, "finished")
    said = agent.start("another theme", paper=str(paper), paper_yes=old)
    new = asked_code(paper)
    assert new != old and f'paper_yes="{new}"' in said and old not in said
    assert "was given to an earlier job, and a yes counts for one start only" in said
    assert asked_code(paper) == new  # the same until a job starts
    assert launched == [first]

    agent.start("another theme", paper=str(paper), paper_yes=new)
    second = files.latest_job()
    assert launched == [first, second] and first != second
    assert files.read_json(second / "job.json")["paper_file"]["code"] == new
    end(second, "finished")
    for used in (old, new):
        for theme in (THEME, "another theme", "a third theme"):
            assert "Ask the owner" in agent.start(theme, paper=str(paper), paper_yes=used)
    assert len(launched) == 2 and asked_code(paper) not in (old, new)


def test_a_stopped_job_goes_on_with_its_own_code_only_for_the_same_request(launched, paper) -> None:
    end(begin(paper), "finished")
    code = asked_code(paper)
    agent.start(THEME, paper=str(paper), paper_yes=code)
    job = files.latest_job()
    end(job)
    for wrong in (code_of(paper), None):  # the finished job's code is not this job's
        assert "Ask the owner" in agent.start(THEME, paper=str(paper), paper_yes=wrong)
    assert "Ask the owner" in agent.start("another theme", paper=str(paper), paper_yes=code)
    assert "Going on with the last job" in agent.start(THEME, paper=str(paper), paper_yes=code)
    assert files.latest_job() == job and launched[1:] == [job, job]


def test_a_job_from_before_the_kept_code_goes_on_with_the_first_digits(launched, paper) -> None:
    job = begin(paper)
    facts = files.read_json(job / "job.json")
    del facts["paper_file"]["code"]
    files.write_json(job / "job.json", facts)
    end(job)
    assert begin(paper) == job and launched == [job, job]


def test_two_calls_at_one_moment_use_a_code_once(launched, paper, monkeypatch) -> None:
    class Lock:
        """While this call waits, another one starts a job with the same code and ends it."""

        def __init__(self, path: Path) -> None:
            pass

        def __enter__(self) -> None:
            asked = {"theme": "another theme", "paper": read_paper(paper).sha256}
            end(files.new_job(asked), "finished")

        def __exit__(self, *problem: object) -> None:
            pass

    with monkeypatch.context() as patched:
        patched.setattr(agent.filelock, "FileLock", Lock)
        said = agent.start(THEME, paper=str(paper), paper_yes=code_of(paper))
    assert "a yes counts for one start only" in said and launched == []


def test_a_yes_without_its_paper_starts_nothing(launched) -> None:
    with pytest.raises(AgentError, match="paper_yes belongs to a paper"):
        agent.start(THEME, paper_yes="3fa1b2c4")
    assert launched == []


def test_a_long_paper_is_cut_and_the_answer_counts_the_rest(launched, tmp_path) -> None:
    path = tmp_path / "long.txt"
    path.write_text("words" * 26_000)
    asks = agent.start(THEME, paper=path)
    assert asks.startswith("long.txt (130,000 characters) has not been sent anywhere.")
    assert "10,000" in asks
    job = begin(path)
    assert len((job / "paper.txt").read_text()) == 120_000
    assert "The last 10,000 characters were not read." in short_text(job)


# --- the job ---


def test_the_same_paper_goes_on_and_another_one_or_none_is_a_new_job(
    launched, paper, tmp_path
) -> None:
    first = begin(paper)
    end(first)
    assert begin(paper) == first
    end(first)
    other = tmp_path / "other.pdf"
    other.write_bytes(pdf_bytes(16))
    second = begin(other)
    end(second)
    agent.start(THEME)
    third = files.latest_job()
    assert len({first, second, third}) == 3
    assert files.read_json(third / "job.json")["paper"] is None
    assert not (third / "paper.txt").exists()


def test_a_job_from_before_the_papers_still_goes_on(launched) -> None:
    asked = {"theme": THEME, "asset_class": "stock", "horizon": 5, "runs": 10, "rounds": None}
    job = files.new_job(asked)
    end(job)
    assert "Going on with the last job" in agent.start(THEME)
    assert launched == [job]


# --- the report ---


def test_the_report_names_the_paper_under_the_theme(launched, paper) -> None:
    job = begin(paper)
    lines = short_text(job).splitlines()
    assert THEME in lines[0]
    assert lines[1].startswith(f"First round from paper.pdf (1 page). {READING}")
    assert "were not read" not in lines[1]


def test_a_paper_without_a_factor_is_said(launched, paper) -> None:
    job = begin(paper)
    (job / "paper-empty").touch()
    text = short_text(job)
    assert (
        "The reader found no factor in paper.pdf that daily prices can make. The rounds follow "
        "the theme alone." in text
    )
    assert "First round from" not in text and READING not in text


def test_the_text_of_a_job_without_a_paper_is_as_before(launched) -> None:
    agent.start(THEME)
    job = files.latest_job()
    created = files.read_json(job / "job.json")["created"][:16]
    assert short_text(job) == (
        f"Research agent (RD-Agent) on '{THEME}'. It is running, run 1 of 10, started {created} "
        "UTC.\n"
        "Model calls: 0, 0.00 USD (at most 60 calls and 10 USD a run). This month, all jobs: "
        "0.00 of 50 USD.\n"
        "Rounds done: 0. Factors tried: 0. Newest first:\n"
        "Panel readings, not tests of a tradable strategy: no order fills were simulated. "
        "Commission 0.10% a side. Stock lists hold survivors only. Each recorded factor counted "
        f"as one try.\nEvery reading in full: {job / 'report.md'}"
    )


def test_the_page_shows_the_first_40_lines_of_each_factor(launched, paper) -> None:
    job = begin(paper)
    folder = job / "factors" / "k1"
    reading = {"name": "year_return", "text": "whole", "readings": {}, "runId": 1}
    files.write_json(folder / "reading.json", reading)
    code = "\n".join(f"line_{n} = {n}" for n in range(1, 51))
    files.write_text(folder / "factor.py", code)
    entry = {"round": 1, "hypothesis": "h", "why": "w", "names": ["year_return"], "factors": ["k1"]}
    entry |= {"observations": "o", "next_idea": "n", "built_on": False}
    files.write_json(job / "rounds" / "0000.json", entry)
    write_report(job)
    page = (job / "report.md").read_text()
    assert "line_1 = 1\n" in page and "line_40 = 40\n" in page
    assert "line_41" not in page
    assert "The first 40 of its 50 lines" in page


# --- the worker and the lists ---


def test_the_worker_takes_the_paper_loop_only_for_a_paper_and_before_the_checkpoint() -> None:
    tree = ast.parse((WORKER / "worker.py").read_text())

    def imports(name: str, inside: ast.AST) -> list[ast.ImportFrom]:
        nodes = ast.walk(inside)
        return [n for n in nodes if isinstance(n, ast.ImportFrom) and n.module == name]

    [branch] = [n for n in ast.walk(tree) if isinstance(n, ast.If) and imports("paper", n)]
    [paper], [normal] = imports("paper", tree), imports("loop", tree)
    assert "'paper'" in ast.unparse(branch.test)
    assert paper in branch.body and normal in branch.orelse
    assert [(a.name, a.asname) for a in paper.names] == [("PaperLoop", "Loop")]
    assert [(a.name, a.asname) for a in normal.names] == [("AlphaLoop", "Loop")]
    [load] = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "load"]
    assert load.value.id == "Loop" and branch.end_lineno < load.lineno


def test_the_lists_name_the_report_reader_and_the_new_call() -> None:
    [row] = [r for r in agent_parts.load_parts() if r["part"].startswith("Report reader")]
    assert row["state"] == "used" and "comes with" not in row["why"]
    [tool] = [tool for tool in load_tools() if tool.id == "research-agent-paper"]
    assert "Read this paper and test its signals overnight." in tool.prompt
