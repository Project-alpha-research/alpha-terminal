"""How to use ALPHA from a Claude session outside the terminal, and the rules for that session.

Prompt that leads here: "How do I use ALPHA from another Claude session?"

Why it is built this way: their server already offers every tool at `/mcp` on this Mac, so nothing
is added to it; what was missing is a page that says so. The assistant in the panel reads our rules
from `USER.md`, and an outside session does not, so `rules()` hands it the same text through the
function that writes that file. The list of calls comes from the folder `tools/`, which the panel
shows too, so it cannot fall behind. Their `run_python` gives back only the last 20,000 characters:
a longer text would lose its first lines, which are the rules, so the list is cut and the rules
never are; the page in the Notebook holds the whole list. The size is counted as JSON, because the
assistant in the panel gets the answer through a bridge that cuts its JSON text at the same number.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from alpha_terminal.ai_rules import RULES_END, RULES_START, rules_block
from alpha_terminal.alpha_panel import load_tools
from alpha_terminal.notebook import Line, layout
from alpha_terminal.own_pages import keep_page, where
from alpha_terminal.paths import state_dir
from alpha_terminal.reports.write import ReportError
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

FOLDER = "ALPHA guide"
NAME = "Use ALPHA from another Claude session"
INDEX = "other-sessions-page.json"
LIMIT = 19_900  # of the 20,000 characters, as JSON; the answer's other fields need the rest
# These three run through a tool of the terminal, which loads the bars and stores the run.
THEIR_TOOLS = {
    "AlphaEngine.run": "run_backtest",
    "AlphaEngine.montecarlo": "run_montecarlo",
    "AlphaEngine.walkforward": "run_walkforward",
}
_LEFT_OUT = (
    "{count} more calls are left out here. In run_python, tool_lines() from "
    "alpha_terminal.alpha_panel names the groups, tool_lines(group) prints the calls of one, and "
    'tool_lines("System") those that look after the terminal.'
)


def _question(prompt: str, module: str) -> str:
    """What the owner wants to know: the first sentence that asks, else the first one.

    The first alone would not do: several prompts begin with "Run my last backtest again."
    """
    sentences = re.split(r"(?<=[.?!])\s", prompt)
    found = next((s for s in sentences if s.endswith("?")), sentences[0])
    # The line ends with the import, so a call named in the sentence would stand there twice.
    found = re.sub(r": (?:use|print) .* from alpha_terminal[\w.]*$", ".", found)
    # Where the sentence goes on with how to call it, only the module goes: the page has a limit.
    return re.sub(rf" from {re.escape(module)}(?!\.?\w)", "", found)


def _size(text: str) -> int:
    return len(json.dumps(text))


def calls() -> list[str]:
    """One line for each thing to ask for: the question, then the import or the tool."""
    lines = []
    for tool in load_tools():
        if tool.call.startswith("page:"):
            continue  # a page of the terminal, which an outside session cannot show
        module, _, function = tool.call.partition(":")
        theirs = THEIR_TOOLS.get(function)
        how = f"the tool {theirs}" if theirs else f"from {module} import {function}"
        lines.append(f"- {_question(tool.prompt, module)} {how}")
    return lines


def _with_calls(text: str, limit: int = LIMIT) -> str:
    """`text` and as many lines of `calls` below it as the limit leaves room for."""
    found = calls()
    whole = "\n".join([text, *found])
    if _size(whole) <= limit:
        return whole
    lines, size = [], _size(f"{text}\n{_LEFT_OUT.format(count=len(found))}")
    for line in found:
        size += _size(f"{line}\n") - 2  # without the quotes around it
        if size > limit:
            break
        lines.append(line)
    return "\n".join([text, *lines, _LEFT_OUT.format(count=len(found) - len(lines))])


def rules() -> str:
    """The research rules the assistant in the terminal has, and ALPHA's calls below them."""
    text = rules_block().removeprefix(RULES_START).removesuffix(RULES_END).strip()
    head = (
        "## ALPHA's calls\n\nRun an import line in the tool run_python and print what the call "
        "returns; help() of it says how to call it. Where a line names a tool, use that tool."
    )
    return _with_calls(f"{text}\n\n{head}\n")


def page(as_page: bool = False, *, api: TerminalApi | None = None) -> str:
    """How to connect another session. `as_page` also writes it as a page of the Notebook."""
    text = Path(__file__).with_suffix(".md").read_text(encoding="utf-8").strip() + "\n"
    if not as_page:
        return _with_calls(text)
    # The limit is that of an answer. A page of the Notebook has none, so it holds every call.
    ending = "\n\n" + _write("\n".join([text, *calls()]), api)
    return _with_calls(text, LIMIT - _size(ending)) + ending


def blocks(text: str) -> list[dict]:
    """One block a part: its heading, then its text in even letters, so the commands stay whole."""
    head, *parts = text.split("\n## ")
    title, _, first = head.partition("\n")
    lines = [Line(title.removeprefix("# "), 28, bold=True), Line(first.strip(), mono=True)]
    for part in parts:
        heading, _, body = part.partition("\n")
        lines += [Line(heading, 18, bold=True), Line(body.strip("\n"), 14, mono=True)]
    return layout(lines, w=960)[0]


def _write(text: str, api: TerminalApi | None) -> str:
    client = api or TerminalApi()
    try:
        action = keep_page(client, state_dir() / INDEX, "page", NAME, FOLDER, blocks(text))
    except (ReportError, TerminalApiError, OSError) as error:
        return f"The page was not written. {str(error)[:300]}"
    finally:
        if api is None:
            client.close()
    return where(action, NAME, FOLDER)
