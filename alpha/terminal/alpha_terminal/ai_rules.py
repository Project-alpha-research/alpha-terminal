"""Put ALPHA's research rules into the owner's `USER.md`, inside a marked block.

Why it is built this way: their assistant reads `USER.md`, the one instruction file the owner can
edit, so that is where the rules must live. It is written through the running terminal's own API,
never by file path, so the terminal's own push of its context files carries it. The block is marked
so a second run replaces only our text and the owner's own lines stay as they are. A block we
cannot read (one marker, a doubled marker) stops the run and changes nothing, because guessing
where the owner's text begins could destroy it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from alpha_terminal.alpha_panel import assistant_tools
from alpha_terminal.terminal_api import TerminalApi

RULES_START = (
    "<!-- alpha-rules:start (written by alpha-terminal seed-rules; edits inside this block "
    "are replaced) -->"
)
RULES_END = "<!-- alpha-rules:end -->"
_USER_FILE = "USER.md"
_RULES_FILE = Path(__file__).with_name("ai_rules.md")


class RulesError(RuntimeError):
    """USER.md holds a rules block that cannot be replaced safely."""


@dataclass(frozen=True)
class RulesResult:
    action: str  # "added", "replaced" or "unchanged"
    message: str


_MESSAGES = {
    "added": (
        "ALPHA research rules added to USER.md. The assistant reads them from its next session."
    ),
    "replaced": "ALPHA research rules in USER.md brought up to date.",
    "unchanged": "ALPHA research rules in USER.md are up to date.",
}


def rules_block() -> str:
    """The rules, then the names of our tools by group; `tool_lines` holds the calls themselves."""
    text = _RULES_FILE.read_text(encoding="utf-8").strip()
    groups: dict[str, list[str]] = {}
    for tool in assistant_tools():
        groups.setdefault(tool.group, []).append(tool.name)
    names = "\n".join(f"- {group}: {'; '.join(tools)}." for group, tools in groups.items())
    return RULES_START + "\n" + text + "\n" + names + "\n" + RULES_END


def merge_rules(user_md: str, block: str) -> str:
    starts, ends = user_md.count(RULES_START), user_md.count(RULES_END)
    if starts == 0 and ends == 0:
        if not user_md.strip():
            return block + "\n"
        return user_md.rstrip("\n") + "\n\n" + block + "\n"
    if starts == 1 and ends == 1 and user_md.index(RULES_START) < user_md.index(RULES_END):
        head, rest = user_md.split(RULES_START, 1)
        return head + block + rest.split(RULES_END, 1)[1]
    if starts != 1 or ends != 1:
        what = f"{starts} start marker(s) and {ends} end marker(s)"
    else:
        what = "the end marker comes before the start marker"
    raise RulesError(
        f"USER.md holds a broken ALPHA rules block ({what}). Remove the lines between the "
        "alpha-rules markers by hand in the AI settings panel, then run alpha-terminal "
        "seed-rules again."
    )


def seed_rules(api: TerminalApi) -> RulesResult:
    files = api.get("/api/ai/instructions")["files"]
    old = next((f["content"] for f in files if f["name"] == _USER_FILE), "")
    new = merge_rules(old, rules_block())
    if new == old:
        action = "unchanged"
    else:
        api.post("/api/ai/instructions", {"name": _USER_FILE, "content": new})
        action = "replaced" if RULES_START in old else "added"
    return RulesResult(action, _MESSAGES[action])
