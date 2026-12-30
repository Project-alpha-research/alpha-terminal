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

import alpha_terminal
import pytest
from alpha_terminal.alpha_panel import GROUPS, load_tools, tool_lines
from alpha_terminal.hunt.grounds import GROUNDS
from alpha_terminal.ideas.find import run_idea
from alpha_terminal.ideas.library import load_records
from alpha_terminal.reports.labels import READING_LABELS
from lse_terminal.engine.approve_bridge import CAPABILITY_TOOLS

# Words with an underscore that are neither a tool nor a call: two arguments and our package.
OTHER_WORDS = {"commission_pct", "alpha_terminal", "my_data"}
# What the assistant writes itself before it is called.
OWN_CALLS = {"rule"}
GROUP_OF_READINGS = "alphaBarsDropped..."  # six readings, which the rules name after it
RULES = (Path(alpha_terminal.__file__).parent / "ai_rules.md").read_text(encoding="utf-8")


def examples(text: str) -> list[str]:
    """The Python in the text: each span in code marks and each block with a call or an import."""
    spans = re.findall(r"`([^`\n]+)`", text)
    blocks = [m[0] for m in re.finditer(r"(?:^ {4}.+\n)+", text, re.MULTILINE)]
    return [
        code
        for code in (*blocks, *spans)
        if re.search(r"^\s*from alpha_terminal|\w\(", code, re.MULTILINE)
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
        case ast.Name(id=name) | ast.Attribute(value=ast.Name(id=name)):
            if name not in known:
                if name in OWN_CALLS or hasattr(builtins, name):
                    return None
                raise LookupError(f"{name} is called and never imported")
            attribute = isinstance(node.func, ast.Attribute)
            return getattr(known[name], node.func.attr) if attribute else known[name]
    return None


def _wrong_choice(node: ast.Call, target: object) -> str:
    """A sentence when the first argument, written in quotes, is none that `target` knows."""
    match node.args:
        case [ast.Constant(value=str(asked)), *_]:
            if target is tool_lines and asked not in GROUPS:
                return f"{asked} is no group of the tools"
            if target is run_idea and asked not in {record.id for record in load_records()}:
                return f"{asked} is no idea of the library"
    return ""


def _call_problems(tree: ast.Module, known: dict[str, object], entries: set[object]) -> list[str]:
    found = []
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
        if wrong := _wrong_choice(node, target):
            found.append(wrong)
    return found


def _word_problems(text: str, imported: set[str]) -> list[str]:
    """The modules and the readings that the text names, in code marks or not, and that are not."""
    found = []
    # A module that an example imports was looked at there.
    for name in sorted(set(re.findall(r"\balpha_terminal(?:\.\w+)+", text)) - imported):
        try:
            pkgutil.resolve_name(name)
        except (ImportError, AttributeError) as error:
            found.append(f"{name}: {error}")
    readings = set(re.findall(r"\balpha[A-Z]\w*", text.replace(GROUP_OF_READINGS, "")))
    return found + [f"{name} is no reading" for name in sorted(readings - set(READING_LABELS))]


def problems(text: str) -> list[str]:
    """What is wrong with the calls and the names of `text`, one line each."""
    known: dict[str, object] = {}
    entries = {pkgutil.resolve_name(t.call) for t in load_tools() if t.prompt}
    found, trees, imported = [], [], set()
    # All imports first: a rule may use what a later rule imports.
    for code in examples(text):
        try:
            tree = ast.parse(inspect.cleandoc(code) if code.startswith(" ") else code)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    imported.add(str(node.module))
                    for one in node.names:
                        known[one.name] = _imported(str(node.module), one.name)
            trees.append((code, tree))
        except (SyntaxError, ImportError, AttributeError) as error:
            found.append(f"{code.strip()}: {error}")
    for code, tree in trees:
        try:
            found += _call_problems(tree, known, entries)
        except (AttributeError, LookupError, TypeError) as error:
            found.append(f"{code.strip()}: {error}")
    return found + _word_problems(text, imported)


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


@pytest.mark.parametrize(
    ("wrong", "said", "right"),
    [
        ("`agent.halt()`", "halt", "`agent.stop()`"),
        ('`forecst("SPY")`', "forecst", '`forecast("SPY")`'),
        ("`sweep(SCRIPT, secs=5)`", "secs", "`sweep(SCRIPT, seconds=5)`"),
        ("`print(hunt.dig(12))`", "dig", "`print(hunt.look(12))`"),
        ("`alpha_terminal.skew`", "alpha_terminal.skew", "`alpha_terminal.sweep`"),
        ("alphaDrawdownDays", "alphaDrawdownDays", "alphaDetail"),
        (
            '`print(run_idea("golden-cross-77", symbol="SPY"))`',
            "golden-cross-77 is no idea",
            '`print(run_idea("moving-average-trend", symbol="SPY"))`',
        ),
        (
            '`print(tool_lines("Trade plans"))`',
            "Trade plans is no group",
            '`print(tool_lines("Trade plan"))`',
        ),
    ],
)
def test_a_wrong_name_in_rule_17_is_found(wrong: str, said: str, right: str) -> None:
    """Rule 17 stands before the import of `hunt` in rule 18 and of `tool_lines` in rule 20."""
    before, after = RULES.split("\n18. ")
    (problem,) = problems(f"{before} Use {wrong}.\n18. {after}")
    assert said in problem
    assert problems(f"{before} Use {right}.\n18. {after}") == []


def test_a_method_of_a_name_that_nothing_imports_is_found() -> None:
    (problem,) = problems("`hunt.look(12)`")
    assert "hunt is called and never imported" in problem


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
