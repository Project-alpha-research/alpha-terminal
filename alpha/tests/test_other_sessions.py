"""A Claude session outside the terminal: the same tools, the same ledger, and a page that says how.

The calls go to the real app as such a session sends them. Two things are replaced: the market data
provider, so nothing leaves this computer, and the one HTTP call that their `run_backtest` makes to
its own server, because nobody listens behind a `TestClient`.
"""

from __future__ import annotations

import json
import re
import urllib.request
from collections.abc import Callable
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest
from alpha_terminal import other_sessions
from alpha_terminal.ai_rules import _RULES_FILE
from alpha_terminal.alpha_panel import load_tools, tool_lines
from alpha_terminal.engine.ledger import read_rows
from alpha_terminal.launcher import build_app
from alpha_terminal.other_sessions import FOLDER, NAME, page, rules
from alpha_terminal.terminal_api import TerminalApi
from fastapi.testclient import TestClient

ADDRESS = "127.0.0.1:7787"
TEXT = Path(other_sessions.__file__).with_suffix(".md").read_text(encoding="utf-8")
SCRIPT = '# run: SPY 1d\ntrades = [{"entry_i": 2, "exit_i": 5}]'
HOW_MANY = "from alpha_terminal.engine.ledger import read_rows; print(len(read_rows()))"


class Recorder:
    name = "lse"

    def __init__(self, bars: pd.DataFrame) -> None:
        self.bars = bars

    def configured(self) -> bool:
        return True

    def candles(self, symbol: str, timeframe: str, **kwargs: object) -> pd.DataFrame:
        return self.bars


@pytest.fixture(autouse=True)
def _own_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LSE_TERMINAL_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))


@pytest.fixture
def client(f10, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    app = build_app()
    app.state.registry.register(Recorder(f10()))
    found = TestClient(app, base_url="http://127.0.0.1")

    def own_server(req: urllib.request.Request, timeout: float | None = None) -> BytesIO:
        answer = found.request(
            req.get_method(), req.selector, content=req.data, headers=dict(req.header_items())
        )
        assert answer.status_code == 200, answer.text
        return BytesIO(answer.content)

    monkeypatch.setattr(urllib.request, "urlopen", own_server)
    return found


def ask(client: TestClient, method: str, **params: object) -> dict:
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    answer = client.post("/mcp", json=body)
    assert answer.status_code == 200
    return answer.json()["result"]


def use(client: TestClient, tool: str, **arguments: object) -> str:
    result = ask(client, "tools/call", name=tool, arguments=arguments)
    assert not result.get("isError"), result
    return result["content"][0]["text"]


def test_a_session_outside_gets_a_run_number_in_the_same_ledger(client: TestClient) -> None:
    started = ask(client, "initialize", protocolVersion="2025-06-18", capabilities={})
    assert started["protocolVersion"] == "2025-06-18"
    assert read_rows() == []
    use(client, "run_backtest", symbol="SPY", timeframe="1d", script=SCRIPT)
    (row,) = read_rows()
    assert row["run_index"] == 1 and row["market"] == "SPY|1d"
    printed = json.loads(use(client, "run_python", code=HOW_MANY))
    assert (printed["exit_code"], printed["stdout"].strip()) == (0, "1")


def test_the_rules_come_whole_through_run_python(client: TestClient) -> None:
    code = "from alpha_terminal.other_sessions import rules; print(rules())"
    printed = json.loads(use(client, "run_python", code=code))
    assert printed["stdout"].rstrip("\n") == rules()


def test_another_host_is_refused(client: TestClient) -> None:
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    assert client.post("/mcp", json=body, headers={"Host": "example.com"}).status_code == 403


def test_every_tool_the_page_names_is_offered(client: TestClient) -> None:
    offered = {tool["name"] for tool in ask(client, "tools/list")["tools"]}
    # What an import line names is a call of ALPHA (run_idea), not a tool.
    named = set(re.findall(r"(?<!import )\brun_[a-z]+\b", page()))
    assert named == {"run_python", "run_backtest", "run_montecarlo", "run_walkforward"}
    assert named <= offered


def test_every_import_line_imports() -> None:
    lines = [
        re.search(r"from alpha_terminal\S* import \w+$", line) for line in other_sessions.calls()
    ]
    imports = [found[0] for found in lines if found]
    assert len(imports) > 40
    assert sum(found is None for found in lines) == len(other_sessions.THEIR_TOOLS)
    exec("\n".join(imports), {})  # noqa: S102 - the lines are what a session would run


def test_a_question_is_the_first_sentence_of_a_prompt() -> None:
    lines = other_sessions.calls()
    assert (
        "- What happened in SPY after three down days in a row? "
        "from alpha_terminal.setup_lab import setup_lab"
    ) in lines
    assert any(line.endswith("the tool run_backtest") for line in lines)


def test_a_line_names_its_module_once_and_keeps_how_to_call_it() -> None:
    lines = other_sessions.calls()
    for line in lines:
        found = re.search(r"from (alpha_terminal\S*) import \w+$", line)
        if found:
            assert len(re.findall(rf"from {re.escape(found[1])}(?!\.?\w)", line)) == 1, line
    assert [line for line in lines if line.count("from alpha_terminal") > 1] == []
    assert (
        "- Put my Home board back: use seed_home with TerminalApi(), and tell me its message. "
        "from alpha_terminal.home.seed import seed_home"
    ) in lines
    assert (
        "- Add private pages to my shelf: use main with ['add-shelf', folder], and tell me its "
        "message. from alpha_terminal.cli import main"
    ) in lines


def test_no_two_calls_are_listed_under_the_same_question() -> None:
    questions = [
        re.split(r" (?:from alpha_terminal\S* import \w+|the tool \w+)$", line)[0]
        for line in other_sessions.calls()
    ]
    assert len(questions) == len(set(questions))
    assert (
        "- Did the look-ahead check find anything, and what does it not show? "
        "from alpha_terminal.engine.lookahead import check"
    ) in other_sessions.calls()


def test_no_line_names_its_module_twice() -> None:
    assert [line for line in other_sessions.calls() if line.count("from alpha_terminal") > 1] == []


def test_the_panel_shows_the_whole_text_too(monkeypatch: pytest.MonkeyPatch) -> None:
    many = [f"- Question number {n}?" for n in range(1_000)]
    for lines in (other_sessions.calls(), many):
        monkeypatch.setattr(other_sessions, "calls", lambda lines=lines: lines)
        for text in (rules(), page()):
            # run_python answers in JSON, and their bridge cuts that answer at 20,000 characters.
            answer = {"exit_code": 0, "stdout": text + "\n", "stderr": "", "note": ""}
            assert len(json.dumps(answer)) < 20_000


def test_the_panel_has_an_entry_for_the_page_and_one_for_the_rules() -> None:
    tools = {tool.id: tool for tool in load_tools()}
    entry = tools["other-sessions"]
    assert (entry.group, entry.name) == ("System", NAME)
    assert entry.prompt.startswith("How do I use ALPHA from another Claude session?")
    assert entry.call == "alpha_terminal.other_sessions:page"
    assert tools["other-session-rules"].call == "alpha_terminal.other_sessions:rules"


def test_the_rules_are_whole_and_short_enough() -> None:
    said = rules()
    assert said.startswith(_RULES_FILE.read_text(encoding="utf-8").strip())
    assert len(said) < 20_000 and len(page()) < 20_000
    assert all(line in said for line in other_sessions.calls()[:20])


def test_a_long_list_is_cut_and_the_rules_never_are(monkeypatch: pytest.MonkeyPatch) -> None:
    first = load_tools()[1]
    many = tuple(
        first.model_copy(update={"prompt": f"Question number {n}? Do it."}) for n in range(1_000)
    )
    monkeypatch.setattr(other_sessions, "load_tools", lambda: many)
    for said in (rules(), page()):
        assert 19_000 < len(said) < 20_000
        *_, last, left = said.split("\n")
        shown = int(re.search(r"Question number (\d+)\?", last)[1]) + 1
        assert left.startswith(f"{1_000 - shown} more calls are left out here.")
    assert rules().startswith(_RULES_FILE.read_text(encoding="utf-8").strip())


@pytest.mark.parametrize("text", [page, rules])
def test_every_call_is_in_the_text_or_in_a_group_that_can_be_found(text: Callable) -> None:
    said = text()
    named = re.findall(r'tool_lines\("([^"]+)"\)', said.splitlines()[-1])
    named += [line.partition(":")[0] for line in tool_lines().splitlines()[:-1]]
    printed = "\n".join(tool_lines(group) for group in named)
    tools = [tool for tool in load_tools() if not tool.call.startswith("page:")]
    lost = [
        tool.id
        for tool, line in zip(tools, other_sessions.calls(), strict=True)
        if line not in said.splitlines() and f"{tool.group} | {tool.name} | " not in printed
    ]
    assert lost == []


def test_the_notebook_page_holds_every_call_also_when_the_answer_is_cut(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    many = [f"- Question number {n}?" for n in range(1_000)]
    monkeypatch.setattr(other_sessions, "calls", lambda: many)
    api = TerminalApi(client=client)
    said = page(as_page=True, api=api)
    assert many[-1] not in said and "more calls are left out here." in said
    (stored,) = guide_pages(api)
    lines = "\n".join(block["text"] for block in stored["blocks"]).split("\n")
    assert [line for line in lines if line.startswith("- Question number")] == many
    assert not any("left out here" in line for line in lines)


def test_the_page_holds_the_two_commands_and_one_address() -> None:
    assert len(TEXT.split("\n")) <= 80
    said = page()
    assert f"claude mcp add --transport http --scope user alpha http://{ADDRESS}/mcp" in said
    assert "claude mcp remove --scope user alpha" in said
    assert set(re.findall(r"https?://([^/\s]+)", said)) == {ADDRESS}
    assert set(re.findall(r"\b\d+\.\d+\.\d+\.\d+(?::\d+)?", said)) == {ADDRESS}
    assert "from alpha_terminal.other_sessions import rules; print(rules())" in said
    assert "$" not in said


def guide_pages(api: TerminalApi) -> list[dict]:
    found = [p for p in api.get("/api/notebooks") if p["folder"] == FOLDER]
    return [api.get(f"/api/notebooks/{p['id']}") for p in found]


def test_two_writings_make_one_page_and_the_owners_change_stays(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    api = TerminalApi(client=client)
    first, second = page(as_page=True, api=api), page(as_page=True, api=api)
    assert first == second
    assert first.endswith(f"It stands in your Notebook, in the folder {FOLDER}, as {NAME}.")
    (stored,) = guide_pages(api)
    assert stored["name"] == NAME
    said = "\n".join(block["text"] for block in stored["blocks"])
    assert "    claude mcp remove --scope user alpha" in said
    assert all(line in said for line in other_sessions.calls())
    stored["blocks"][0]["text"] = "My own words"
    api.put(f"/api/notebooks/{stored['id']}", stored)
    assert "so it stays as you left it" in page(as_page=True, api=api)  # also with the old text
    monkeypatch.setattr(other_sessions, "calls", lambda: ["- A new call"])
    assert "so it stays as you left it" in page(as_page=True, api=api)
    (stored,) = guide_pages(api)
    assert stored["blocks"][0]["text"] == "My own words"


def test_the_sentence_on_where_the_page_stands_counts_in_the_limit(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(other_sessions, "calls", lambda: [f"- Number {n}?" for n in range(2_000)])
    printed = page(as_page=True, api=TerminalApi(client=client))
    assert "more calls are left out here." in printed
    assert printed.endswith(f"as {NAME}.")
    assert len(json.dumps(printed)) <= other_sessions.LIMIT
    answer = {"exit_code": 0, "stdout": printed + "\n", "stderr": "", "note": ""}
    assert len(json.dumps(answer)) < 20_000


def test_a_terminal_that_does_not_answer_is_one_sentence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_URL", "http://127.0.0.1:9")
    last = page(as_page=True).split("\n")[-1]
    assert last.startswith("The page was not written. ALPHA Terminal does not answer")


def test_the_docs_point_to_the_shipped_page() -> None:
    line = (Path(__file__).parents[1] / "docs" / "other-sessions.md").read_text(encoding="utf-8")
    assert len(line.strip().split("\n")) == 1
    assert "alpha/terminal/alpha_terminal/other_sessions.md" in line
