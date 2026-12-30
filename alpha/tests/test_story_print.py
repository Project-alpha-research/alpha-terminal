"""The story of an idea as a page to print: the same parts, safe text, and its route.

The page is asked for through the app, as the owner's browser does.
"""

from __future__ import annotations

import base64
import re
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree

import pandas as pd
import pytest
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.ideas.card import add_run, idea_card
from alpha_terminal.ideas.saved import save_idea
from alpha_terminal.ideas.story import Code, Part, Table, idea_story, story_parts
from alpha_terminal.ideas.story_print import story_html, story_id, story_page, way_of_the_data
from alpha_terminal.ideas.story_records import Records
from alpha_terminal.launcher import build_app
from alpha_terminal.notebook import safe_text
from alpha_terminal.setup_lab import setup_lab
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

pytestmark = pytest.mark.usefixtures("state")

NAME = "Gold in January"
SCRIPT = (
    "# Costs $1 & <more>.\n"
    'trades = [{"entry_i": i, "exit_i": i + 5} for i in range(20, len(df) - 6, 7)]'
)


@pytest.fixture
def client() -> TestClient:
    return TestClient(build_app(), base_url="http://127.0.0.1")


@pytest.fixture
def api(client: TestClient) -> TerminalApi:
    return TerminalApi(client=client)


def run_for(frame: pd.DataFrame, name: str = NAME, symbol: str = "XAU/USD", **options) -> int:
    AlphaEngine().run(SCRIPT, frame, symbol, "1d", options)
    add_run(name, len(read_rows()))
    return len(read_rows())


class Page(HTMLParser):
    """The tags with their attributes, and the text that a reader sees."""

    def __init__(self, text: str) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict]] = []
        self.said: list[str] = []
        self.feed(text)

    def handle_starttag(self, tag: str, attrs: list) -> None:
        self.tags.append((tag, dict(attrs)))

    def handle_data(self, data: str) -> None:
        self.said.append(data)

    @property
    def text(self) -> str:
        return " ".join(" ".join(self.said).split())


def printed(client: TestClient, name: str = NAME) -> str:
    answer = client.get(f"/api/alpha/story/{story_id(name)}")
    assert answer.status_code == 200
    return answer.text


def drawing(client: TestClient, name: str = NAME) -> ElementTree.Element:
    (image,) = [attrs for tag, attrs in Page(printed(client, name)).tags if tag == "img"]
    kind, _, packed = image["src"].partition(",")
    assert kind == "data:image/svg+xml;base64"
    return ElementTree.fromstring(base64.b64decode(packed))


def drawn_words(client: TestClient, name: str = NAME) -> str:
    return " ".join("".join(t.itertext()) for t in drawing(client, name).iter())


def test_both_outputs_hold_every_sentence_and_cell(
    walk400: pd.DataFrame, client: TestClient, api: TerminalApi
) -> None:
    idea_card(NAME, claim="Gold < silver & more", rivals="The dollar", api=api)
    run_for(walk400)
    run_for(walk400, commission_pct=0)
    idea_story(NAME, api=api)
    (listed,) = [p for p in api.get("/api/notebooks") if p["name"] == f"Story: {NAME}"]
    blocks = api.get(f"/api/notebooks/{listed['id']}")["blocks"]
    book = " ".join(" ".join(b.get("text", "") for b in blocks).split())
    page = Page(printed(client)).text
    count = 0
    for part in story_parts(NAME):
        said = [part.heading]
        for item in part.items:
            if isinstance(item, Table):
                said += [cell for row in item.rows for cell in row]
            else:
                said.append(item.text if isinstance(item, Code) else item)
        count += len(said)
        for one in said:
            assert " ".join(one.split()) in page
            assert " ".join(safe_text(one).split()) in book
    assert count > 40
    assert [b["type"] for b in blocks].count("image") == 1


def test_the_page_is_whole_and_holds_nothing_from_outside(
    walk400: pd.DataFrame, client: TestClient, api: TerminalApi
) -> None:
    run_for(walk400)
    idea_story(NAME, api=api)
    text = printed(client)
    page = Page(text)
    assert "<script" not in text.lower()
    assert not [
        a for _, attrs in page.tags for a in ("src", "href") if attrs.get(a, "").startswith("http")
    ]
    assert re.search(r"@page\s*{\s*size:\s*A4;\s*margin:\s*18mm", text)
    assert "break-inside: avoid" in text
    assert {"table", "pre", "h2"} <= {tag for tag, _ in page.tags}
    answer = client.get(f"/api/alpha/story/{story_id(NAME)}")
    assert answer.headers["content-type"].startswith("text/html")
    assert answer.headers["content-security-policy"] == (
        "default-src 'none'; style-src 'unsafe-inline'; img-src data:"
    )


def test_a_name_with_tags_is_only_text(
    walk400: pd.DataFrame, client: TestClient, api: TerminalApi
) -> None:
    name = "<b>x</b>"
    idea_card(name, claim="<i>rises</i>", api=api)
    run_for(walk400, name)
    idea_story(name, api=api)
    page = Page(printed(client, name))
    assert not {"b", "i"} & {tag for tag, _ in page.tags}
    assert "Story: <b>x</b>" in page.text and "<i>rises</i>" in page.text
    assert "<b>x</b>" in drawn_words(client, name)


def test_only_a_known_id_has_a_page(
    walk400: pd.DataFrame, client: TestClient, api: TerminalApi, state: Path
) -> None:
    run_for(walk400)
    idea_story(NAME, api=api)
    (state / "stories" / "A.html").write_text("secret")
    (state / "config.html").write_text("secret")
    wrong = ["..%2F..%2Fconfig", "..%2Fconfig", "A.html", "A", "gold-in-january-000000", "a" * 81]
    for one in wrong:
        answer = client.get(f"/api/alpha/story/{one}")
        assert (one, answer.status_code) == (one, 404)
        assert "secret" not in answer.text
    gone = client.get("/api/alpha/story/gold-in-january-000000")
    assert gone.headers["content-type"].startswith("text/html")
    assert "There is no story with this id. Ask for the story again." in Page(gone.text).text
    assert "{" not in gone.text
    outside = TestClient(client.app, base_url="http://example.com")
    assert outside.get(f"/api/alpha/story/{story_id(NAME)}").status_code != 200


def test_an_id_never_leaves_the_folder_of_the_stories(state: Path) -> None:
    (state / "stories" / "x").mkdir(parents=True)
    (state / "config.html").write_text("secret")
    for one in ("x/../../config", "x\n", ""):
        answer = story_page(one)
        assert answer.status_code == 404
        assert b"secret" not in answer.body


def test_every_kind_of_text_on_the_page_is_escaped() -> None:
    parts = [Part("<h>", ("<p1>", Code("<c>"), Table((("<th1>", "b"), ("<td1>", "d")))))]
    page = Page(story_html("<t>", parts, "<svg/>"))
    assert not {"h", "p1", "c", "th1", "td1", "t"} & {tag for tag, _ in page.tags}
    assert all(word in page.text for word in ("<t>", "<h>", "<p1>", "<c>", "<th1>", "<td1>"))


def test_two_names_with_one_slug_have_two_files(
    walk400: pd.DataFrame, client: TestClient, api: TerminalApi, state: Path
) -> None:
    for name in ("Gold, January", "Gold January"):
        run_for(walk400, name)
        idea_story(name, api=api)
    files = sorted(path.name for path in (state / "stories").glob("*.html"))
    assert len(files) == 2
    digits = sha256(b"gold, january").hexdigest()[:6]
    assert f"gold-january-{digits}.html" in files
    assert "Story: Gold, January" in Page(printed(client, "Gold, January")).text
    assert story_id("  GOLD   january ") == story_id("Gold January")
    assert re.fullmatch(r"[a-z0-9-]{1,80}", story_id("x " * 400))
    assert re.fullmatch(r"[a-z0-9-]{1,80}", story_id("黄金"))


def test_the_drawing_tells_the_way_of_the_data(
    walk400: pd.DataFrame, client: TestClient, api: TerminalApi
) -> None:
    run_for(walk400)
    run_for(walk400, commission_pct=0.25)
    idea_story(NAME, api=api)
    row, said = read_rows()[-1], drawn_words(client)
    for words in (
        "Bars",
        "400 days",
        "Cleaning",
        "0 bars dropped",
        row["script_hash"][:8],
        f"version {row['engine_version']}",
        "0.25% a side",
        "2 runs",
        "2 tries",
    ):
        assert words in said
    root = drawing(client)
    ns = "{http://www.w3.org/2000/svg}"
    assert len([r for r in root.iter(f"{ns}rect") if r.get("stroke")]) == 5
    assert all(float(t.get("x")) < 720 for t in root.iter(f"{ns}text"))


def test_a_second_call_changes_no_byte(
    walk400: pd.DataFrame, client: TestClient, api: TerminalApi, state: Path
) -> None:
    run_for(walk400)
    rows = read_rows()
    said = idea_story(NAME, api=api)
    (file,) = (state / "stories").iterdir()
    before = (file.read_bytes(), file.stat().st_mtime_ns)
    assert idea_story(NAME, api=api) == said
    assert (file.read_bytes(), file.stat().st_mtime_ns) == before
    assert read_rows() == rows
    assert (
        f"For a PDF open http://127.0.0.1:9/api/alpha/story/{story_id(NAME)} in your browser "
        "and print it (Cmd+P, Save as PDF)."
    ) in said
    assert len(said) < 1500


def test_without_a_print_page_the_notebook_page_is_still_made(
    walk400: pd.DataFrame, api: TerminalApi, state: Path
) -> None:
    run_for(walk400)
    (state / "stories").write_text("a file stands where the folder should be")
    said = idea_story(NAME, api=api)
    assert "Open Workspace, Notebook, Story: Gold in January." in said
    assert "There is no page to print:" in said and "For a PDF" not in said
    assert [p["name"] for p in api.get("/api/notebooks")] == [f"Story: {NAME}"]


def test_an_idea_without_a_finished_run_has_both_pages(
    client: TestClient, api: TerminalApi
) -> None:
    idea_card(NAME, claim="Gold rises", api=api)
    assert "For a PDF open" in idea_story(NAME, api=api)
    assert "no finished run" in drawn_words(client)


def test_a_setup_on_the_owners_file_names_it_in_the_story_and_the_drawing(
    walk400: pd.DataFrame, client: TestClient, api: TerminalApi
) -> None:
    source = "My Data file 'RIVER', a local file and not LSE market data"
    walk400.attrs["note"] = f"Data: {source}."
    setup_lab(walk400, lambda df: df.close > df.close.shift(1), symbol="RIVER", horizons=5)
    add_run(NAME, 1)
    idea_story(NAME, api=api)
    assert f"Source: {source}." in Page(printed(client)).text
    assert "My Data file 'RIVER'" in drawn_words(client)


def test_a_long_source_and_a_strange_name_keep_the_drawing_readable(
    walk400: pd.DataFrame, client: TestClient, api: TerminalApi
) -> None:
    name = "Gold\x07 \x00 rises"
    run_for(walk400, name, alpha_data_source="My Data file <gold> & " + "more words " * 15)
    idea_story(name, api=api)
    said = drawn_words(client, name)
    assert "My Data file" in said and "<gold> &" in said and "..." in said
    ns = "{http://www.w3.org/2000/svg}"
    assert all(float(t.get("y")) < 120 for t in drawing(client, name).iter(f"{ns}text"))


def test_the_drawing_names_the_code_of_a_setup_test_only_for_its_own_run() -> None:
    row = {"run_index": 3, "kind": "scan", "market": "XAU/USD|1d", "engine_version": 9}
    code = "def rule(df):\n    return df.close > 1"
    digits = sha256(code.encode()).hexdigest()[:8]
    for run, shown in ((3, True), (2, False)):
        records = Records("Gold", {"run": run, "code": code}, False, [], {}, [row], [row])
        assert (f"code {digits}" in way_of_the_data(records)) is shown


def test_the_drawing_and_the_answer_name_the_market_of_the_saved_idea(
    walk400: pd.DataFrame, client: TestClient, api: TerminalApi
) -> None:
    for name, symbol in (("Rule on A", "XAU/USD"), ("Rule on B", "SPY")):
        AlphaEngine().run(SCRIPT, walk400, symbol, "1d", {})
        save_idea(name, run=len(read_rows()), api=api)
    assert "Newest result: run 1, XAU/USD 1d." in idea_story("Rule on A", api=api)
    drawn = drawn_words(client, "Rule on A")
    assert "XAU/USD 1d" in drawn and "SPY" not in drawn


def test_a_long_source_is_cut_between_two_words(
    walk400: pd.DataFrame, client: TestClient, api: TerminalApi
) -> None:
    source = "Yahoo Finance bars in regular trading hours only, from the files on this machine"
    assert len(source) == 80
    run_for(walk400, alpha_data_source=source)
    idea_story(NAME, api=api)
    ns = "{http://www.w3.org/2000/svg}"
    drawn = ["".join(text.itertext()) for text in drawing(client).iter(f"{ns}text")]
    lines = drawn[drawn.index("400 days") + 1 : drawn.index("Cleaning")]
    assert lines[-1].endswith("...")
    whole = " ".join(lines).removesuffix("...")
    assert source.startswith(whole) and source[len(whole)] == " "
