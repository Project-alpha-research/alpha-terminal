"""Every call that the assistant's rules name is real code, takes the arguments as they are written
there, and stands in the list of tools; every reading and every tool of theirs exists too.

Why it is built this way: the rules go into every chat, and a wrong call there costs an error in
each of them. The examples are read as Python and never run: a call may take minutes or spend money.
"""

from __future__ import annotations

import ast
import builtins
import inspect
import pkgutil
import re
from pathlib import Path
from types import ModuleType

import alpha_terminal
import pytest
from alpha_terminal.alpha_panel import load_tools
from alpha_terminal.hunt.grounds import GROUNDS
from alpha_terminal.reports.labels import READING_LABELS
from lse_terminal.engine.approve_bridge import CAPABILITY_TOOLS

# Words with an underscore that are neither a tool nor a call: an argument and our package.
OTHER_WORDS = {"commission_pct", "alpha_terminal"}
RULES = (Path(alpha_terminal.__file__).parent / "ai_rules.md").read_text(encoding="utf-8")


def examples(text: str) -> list[str]:
    """The Python in the text: each span in code marks with a call or an import, each block."""
    spans = re.findall(r"`([^`\n]+)`", text)
    blocks = [m[0] for m in re.finditer(r"(?:^ {4}.+\n)+", text, re.MULTILINE)]
    return [
        code
        for code in (*blocks, *spans)
        if re.search(r"^\s*from alpha_terminal|\bprint\(", code, re.MULTILINE)
    ]


def _imported(module: str, name: str) -> object:
    """What `from module import name` gives: the name in the module, else a module of that name."""
    try:
        return pkgutil.resolve_name(f"{module}:{name}")
    except AttributeError:
        return pkgutil.resolve_name(f"{module}.{name}")


def _called(node: ast.Call, known: dict[str, object]) -> object | None:
    """The object of ours that is called, or None for a call that is not to code of ours."""
    match node.func:
        case ast.Name(id=name) if name in known:
            return known[name]
        case ast.Name(id=name) if not hasattr(builtins, name):
            raise LookupError(f"{name} is called and never imported")
        case ast.Attribute(value=ast.Name(id=name), attr=attr) if isinstance(
            known.get(name), ModuleType
        ):
            return getattr(known[name], attr)
    return None


def problems(text: str) -> list[str]:
    """What is wrong with the calls of `text`, one line each."""
    known: dict[str, object] = {}
    entries = {pkgutil.resolve_name(t.call) for t in load_tools() if t.prompt}
    found = []
    for code in examples(text):
        try:
            tree = ast.parse(inspect.cleandoc(code) if code.startswith(" ") else code)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    for one in node.names:
                        known[one.name] = _imported(str(node.module), one.name)
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                target = _called(node, known)
                if target is None:
                    continue
                named = {keyword.arg: None for keyword in node.keywords}
                inspect.signature(target).bind(*node.args, **named)
                if target not in entries:
                    found.append(f"{ast.unparse(node.func)} has no entry in the list of tools")
        except (SyntaxError, ImportError, AttributeError, LookupError, TypeError) as error:
            found.append(f"{code.strip()}: {error}")
    return found


def test_every_call_of_the_rules_exists_with_its_arguments_and_has_an_entry() -> None:
    assert len(examples(RULES)) > 20  # the patterns above still find the calls
    assert problems(RULES) == []


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("`from alpha_terminal.sweep import sweeep; print(sweeep(SCRIPT))`", "sweeep"),
        ("`from alpha_terminal.swept import sweep; print(sweep(SCRIPT))`", "swept"),
        ("`from alpha_terminal.sweep import sweep; print(sweep())`", "script"),
        ("`from alpha_terminal.sweep import sweep; print(sweep(S, second=9))`", "second"),
        ("`from alpha_terminal import sweep; print(sweep.sweeep(S))`", "sweeep"),
        ("`print(sweep(SCRIPT))`", "never imported"),
        ("`from alpha_terminal.sweep import sweep; print(sweep(S)`", "never closed"),
        ("`from alpha_terminal.alpha_panel import load_tools; print(load_tools())`", "no entry"),
        ("    from alpha_terminal.sweep import sweep\n    sweep(nothing=1)\n", "nothing"),
    ],
)
def test_a_wrong_call_is_found(text: str, said: str) -> None:
    (problem,) = problems(text)
    assert said in problem


def test_every_reading_and_every_tool_of_theirs_exists() -> None:
    readings = set(re.findall(r"`(alpha[A-Z]\w+)`", RULES))
    assert len(readings) > 20
    assert readings <= set(READING_LABELS)
    theirs = set(re.findall(r"`((?:run|get|read|write|import|list)_\w+)`", RULES))
    assert {"run_backtest", "run_montecarlo", "run_walkforward"} <= theirs
    assert theirs <= {tool["name"] for tool in CAPABILITY_TOOLS}


def unknown_names(text: str) -> list[str]:
    """The words like `word_word` that name no tool of theirs and nothing an example uses."""
    known = OTHER_WORDS | {tool["name"] for tool in CAPABILITY_TOOLS}
    for code in examples(text):
        for node in ast.walk(ast.parse(inspect.cleandoc(code) if code.startswith(" ") else code)):
            if isinstance(node, ast.ImportFrom):
                known |= {*str(node.module).split("."), *(one.name for one in node.names)}
            elif isinstance(node, ast.Call):
                known.add(ast.unparse(node.func).rpartition(".")[2])
    return sorted(set(re.findall(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b", text)) - known)


def test_every_name_in_the_rules_is_a_tool_or_a_call() -> None:
    assert unknown_names(RULES) == []


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("For quokkas use the tool `open_quokka`.", ["open_quokka"]),
        ("For quokkas use quokka_test from alpha_terminal.quokka.", ["quokka_test"]),
        ("Use the tool `run_backtest`", []),
        ("use run_python", []),
    ],
)
def test_an_unknown_name_in_the_rules_is_found(text: str, said: list[str]) -> None:
    assert unknown_names(text) == said
    assert unknown_names(f"{RULES}\n{text}") == said


def test_the_rules_are_numbered_in_order_and_point_to_rules_that_exist() -> None:
    numbers = [int(n) for n in re.findall(r"^(\d+)\. ", RULES, re.MULTILINE)]
    assert numbers == list(range(1, len(numbers) + 1))
    pointed = {
        int(n)
        for part in re.findall(r"\(rules? ([\d and]+)\)", RULES)
        for n in re.findall(r"\d+", part)
    }
    assert pointed and pointed <= set(numbers)


def test_the_rule_of_the_hunt_names_every_ground_and_no_other() -> None:
    (listed,) = re.findall(r"The grounds are ([^.]+)\.", RULES)
    assert sorted(re.findall(r'"(\w+)"', listed)) == sorted(GROUNDS)


def test_the_rules_are_short_enough_for_every_chat() -> None:
    assert len(RULES) < 12_000
