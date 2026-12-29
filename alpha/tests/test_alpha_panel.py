"""The ALPHA panel's list, status and two buttons, tested over HTTP.

`ALPHA_OPS` is a small shell script that writes down its arguments, so no test starts a real scan.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import os
import pkgutil
import re
import time
import typing
from collections.abc import Callable, Iterable
from functools import cache
from pathlib import Path
from types import ModuleType, SimpleNamespace

import alpha_terminal
import lse_terminal
import pandas as pd
import pytest
from alpha_terminal import setup_lab
from alpha_terminal.alpha_panel import Tool, ToolsError, load_tools, tool_lines, write_guards
from alpha_terminal.cli import main
from alpha_terminal.engine.runner import AlphaEngine
from alpha_terminal.ideas import card, find, origin, saved, together
from alpha_terminal.launcher import build_app
from alpha_terminal.paths import state_dir
from alpha_terminal.text import Reading
from fastapi import FastAPI
from fastapi.testclient import TestClient

STATIC = Path(lse_terminal.__file__).parent / "ui" / "static"
OWN_PAGE = {"Origin": "http://127.0.0.1", "Sec-Fetch-Site": "same-origin"}
NOT_SET_UP = "System status is not set up here."
RUN = "/api/alpha/system/run"
# Finished calls that need no entry of their own, by the module they are written in: the reason.
NO_ENTRY = {
    ("alpha_terminal.company.events", "company_event_days"): "event_days calls it for a company",
    ("alpha_terminal.company.moments", "after_moments"): "company_event_days calls it",
    ("alpha_terminal.context.known", "known_names"): (
        "the names known_on takes; the entry Outside data lists them"
    ),
    ("alpha_terminal.follow.book", "update_follows"): "the daily scan calls it",
    ("alpha_terminal.forecast.weights", "weights_here"): (
        "says if the weights are on this computer; forecast and allow_weights ask it"
    ),
    ("alpha_terminal.home.brief_page", "page_html"): "the page as HTML; brief_page writes it",
    ("alpha_terminal.hunt.signals", "one_market"): (
        "the script that the hunt writes for an idea calls it; that script is text"
    ),
    ("alpha_terminal.ideas.card", "card_names"): (
        "the names of the cards as data; idea_story reads them"
    ),
    ("alpha_terminal.ideas.card", "page_card"): "the page of a saved idea calls it",
    ("alpha_terminal.ideas.card", "read_cards"): (
        "the cards as data; what_do_we_know and cards read them"
    ),
    ("alpha_terminal.ideas.card", "reason_lines"): "the page of a saved idea calls it",
    ("alpha_terminal.ideas.card", "runs_of"): "the runs of a card as data; idea_card prints them",
    (
        "alpha_terminal.ideas.memory",
        "entry_line",
    ): "one idea of the queue in words; queue prints it",
    ("alpha_terminal.ideas.memory", "lesson_line"): "one lesson in words; lessons prints it",
    ("alpha_terminal.ideas.memory", "today"): "the day of today as text, for the records",
    ("alpha_terminal.ideas.saved", "load_ideas"): (
        "the saved ideas as data; ideas_together and tomorrow read them"
    ),
    ("alpha_terminal.ideas.saved", "report_pages"): (
        "the pages of the saved ideas as data; explain looks a line up on them"
    ),
    ("alpha_terminal.ideas.saved", "saved_idea"): "one saved idea as data; follow reads it",
    ("alpha_terminal.ideas.saved", "with_name"): (
        "finds an idea by its name; saved_idea, unfollow and idea_story use it"
    ),
    ("alpha_terminal.ideas.saved", "write_page_again"): "the idea card calls it after a change",
    ("alpha_terminal.ideas.shelf", "crop"): "cuts a text to a length",
    ("alpha_terminal.ideas.shelf", "study_line"): "one study in words; run_idea prints it",
    ("alpha_terminal.ideas.story", "story_parts"): (
        "the story as data; idea_story writes the same parts on a page"
    ),
    ("alpha_terminal.ideas.together", "joined_returns"): (
        "the returns of the ideas as data; ideas_together and mix_ideas read them"
    ),
    ("alpha_terminal.ideas.together", "said_lines"): (
        "what was left out, in words; ideas_together and mix_ideas print it"
    ),
    ("alpha_terminal.kept.read", "kept_on"): (
        "puts kept values on bars inside a rule; kept_since is what the owner asks for"
    ),
    ("alpha_terminal.learn.cards", "card_for"): "one card as data; explain prints it",
    ("alpha_terminal.rank_markets.race", "race"): (
        "rank_markets calls it when it gets several models"
    ),
    ("alpha_terminal.research.agent", "resume"): (
        "agent.status and the start of the terminal call it when a job was cut off"
    ),
    ("alpha_terminal.shapes.unusual", "unusual_tables"): "the daily scan calls it",
}
# Modules with an entry whose other functions that return text are not looked at. One reason for
# all: they are mostly small helpers, a line or a key for a text that a call with an entry prints.
HELPERS = {
    f"alpha_terminal.{name}"
    for name in (
        "ai_rules",
        "anatomy",
        "compare_runs",
        "engine.lookahead",
        "engine.trials",
        "home.bars",
        "hunt.work",
        "ideas.library",
        "own_trades.review",
        "owner_settings",
        "reports.write",
        "research.correlations",
        "research.panel_test",
        "sweep",
        "why_losing",
    )
}
# A call as a prompt writes it: its name and its arguments, which may hold a call themselves.
WRITTEN = re.compile(r"([\w.]+)\(((?:[^()]|\([^()]*\))*)\)")
FROM = re.compile(
    r"(?:([\w.]+) (and|with|without an?) )?([\w.]+=?) from (alpha_terminal(?:\.\w+)*)"
)
ENTRY = """group = "{group}"
name = "Name"
what = "One sentence."
prompt = "{prompt}"
call = "alpha_terminal.sweep:sweep"
"""


@pytest.fixture(autouse=True)
def _no_system(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ALPHA_SYSTEM_STATUS", raising=False)
    monkeypatch.delenv("ALPHA_OPS", raising=False)


@pytest.fixture
def client() -> TestClient:
    return TestClient(build_app(), base_url="http://127.0.0.1")


@pytest.fixture
def ops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[], list[str]]:
    """A fake program that runs until the file `go` exists; the call gives the lines it wrote."""
    calls, program = tmp_path / "calls", tmp_path / "alpha ops"
    program.write_text(
        f'#!/bin/sh\necho "$# $* $$" >> "{calls}"\n'
        f'n=0; while [ ! -e "{tmp_path}/go" ] && [ $n -lt 200 ]; do sleep 0.05; n=$((n+1)); done\n'
    )
    program.chmod(0o755)
    monkeypatch.setenv("ALPHA_OPS", str(program))
    yield lambda: calls.read_text().splitlines() if calls.exists() else []
    (tmp_path / "go").touch()


def wait_for(ready: Callable[[], object]) -> None:
    end = time.monotonic() + 10
    while not ready():
        assert time.monotonic() < end, "nothing happened within 10 seconds"
        time.sleep(0.02)


def test_the_tools_are_served_by_group_then_place_then_id(
    client: TestClient, tmp_path: Path
) -> None:
    res = client.get("/api/alpha/tools")
    assert res.status_code == 200
    files = {path.stem for path in (Path(alpha_terminal.__file__).parent / "tools").iterdir()}
    assert sorted(t["id"] for t in res.json()) == sorted(files)
    assert [t["id"] for t in res.json()] == [tool.id for tool in load_tools()]
    assert set(res.json()[0]) == {"id", "group", "name", "what", "prompt", "call"}
    for name, group, place in [
        ("d", "Learn", ""),
        ("c", "Learn", ""),
        ("b", "Learn", "place = 20"),
        ("a", "Learn", "place = 30"),
        ("z", "Test it", ""),
    ]:
        text = ENTRY.format(group=group, prompt="Go") + place
        (tmp_path / f"{name}.toml").write_text(text, encoding="utf-8")
    assert [tool.id for tool in load_tools(tmp_path)] == ["z", "b", "a", "c", "d"]


def test_every_call_exists() -> None:
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    ours = {route.path for route in build_app().routes}
    for tool in load_tools():
        if tool.call.startswith("page:/"):
            assert tool.call.removeprefix("page:") in ours, tool.id
        elif tool.call.startswith("page:"):
            section, _, sub = tool.call.removeprefix("page:").partition("/")
            assert f'id="rail-{section}"' in page, tool.id
            # Their page draws the second row of tabs from this list in app.js.
            assert not sub or f'{{ id: "{sub}"' in script, tool.id
        else:
            assert callable(pkgutil.resolve_name(tool.call)), tool.id


def test_their_page_still_has_what_our_script_uses() -> None:
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    for name in ("terminal-theme", "ai-rail", "air-expand", "air-chat", "air-mode-chat"):
        assert f'id="{name}"' in page
    for name in ("air-msgs", "air-input", "air-composer"):
        assert f'id="{name}"' in page
    assert "\nfunction viewOpen(id) {" in script
    assert 'w.id = "air-welcome";' in script


def test_every_prompt_is_short_and_unique() -> None:
    prompts = [t.prompt for t in load_tools() if t.prompt]
    assert len(prompts) == len(set(prompts))
    # The message box reads a first "/" as a command.
    assert all(len(p) < 200 and not p.startswith("/") for p in prompts)


def resolved(module: str, name: str) -> object:
    """What `name from module` means: the name in the module, else a module of that name."""
    try:
        return pkgutil.resolve_name(f"{module}:{name}")
    except AttributeError:
        return pkgutil.resolve_name(f"{module}.{name}")


def names_from(tool: Tool) -> list[tuple[str, str]]:
    """The module and the name for each "name from alpha_terminal.module" of the prompt."""
    if not tool.prompt:
        return []
    takes = inspect.signature(pkgutil.resolve_name(tool.call)).parameters
    pairs = []
    for before, word, name, module in FROM.findall(WRITTEN.sub(r"\1", tool.prompt)):
        # "follow with challenger= from": the word before `from` can be an argument of the call.
        argument = word.startswith("with") and (name.endswith("=") or name in takes)
        if before and (word == "and" or argument):
            pairs.append((module, before))
        if not argument:
            pairs.append((module, name))
    return pairs


def prompt_problems(tool: Tool) -> list[str]:
    """What is wrong with the calls that the prompt of `tool` writes, one line each."""
    if not tool.prompt:
        return []
    target = pkgutil.resolve_name(tool.call)
    takes = inspect.signature(target)
    pairs, found = names_from(tool), []
    for module, name in pairs:
        try:
            resolved(module, name)
        except (AttributeError, ImportError) as error:
            found.append(f"{tool.id}: {name} from {module}: {error}")
    known = {"TerminalApi", *(name for _, name in pairs)}
    for name, arguments in WRITTEN.findall(tool.prompt):
        if name.rpartition(".")[2] != re.split(r"[:.]", tool.call)[-1]:
            if name not in known:
                found.append(f"{tool.id}: {name} is not the call of this entry")
            continue
        try:
            call = ast.parse(f"{name}({arguments})", mode="eval").body
            takes.bind(*call.args, **{keyword.arg: None for keyword in call.keywords})
        except (SyntaxError, TypeError) as error:
            found.append(f"{tool.id}: {name}({arguments}): {error}")
    rest = WRITTEN.sub(r"\1", tool.prompt)
    if re.search(r"\w\(", rest):
        found.append(f"{tool.id}: a call has no closing bracket")
    for word in re.findall(r"(\w+)=", rest):
        if word not in takes.parameters:
            found.append(f"{tool.id}: {word}= is no argument of {tool.call}")
    return found


@cache
def our_modules() -> tuple[ModuleType, ...]:
    """Every public module of ours, imported."""
    found = pkgutil.walk_packages(alpha_terminal.__path__, "alpha_terminal.")
    return tuple(importlib.import_module(one.name) for one in found if "._" not in one.name)


def returns(function: Callable) -> object:
    """The return type alone: another annotation may name a type that only a type checker sees."""
    written = inspect.unwrap(function)
    only = SimpleNamespace(
        __annotations__={"return": written.__annotations__.get("return")},
        __type_params__=written.__type_params__,
    )
    return typing.get_type_hints(only, written.__globals__)["return"]


def finished_calls(modules: Iterable[ModuleType], tools: list[Tool]) -> set[tuple[str, str]]:
    """The module it is written in and the name of each finished call; classes are left out."""
    texts = {tool.call.partition(":")[0] for tool in tools} - HELPERS
    whole = {module.__name__ for module in (find, card, origin, saved, together)}
    calls = set()
    for module in modules:
        if hasattr(module, "__path__"):
            listed = {name: getattr(module, name) for name in getattr(module, "__all__", ())}
            calls |= {(f.__module__, n) for n, f in listed.items() if inspect.isfunction(f)}
        for name, function in inspect.getmembers(module, inspect.isfunction):
            if function.__module__ != module.__name__ or name.startswith("_"):
                continue
            kind = returns(function)
            reading = inspect.isclass(kind) and issubclass(kind, Reading)
            text = kind is str and module.__name__ in texts
            if reading or text or module.__name__ in whole:
                calls.add((module.__name__, name))
    return calls


@cache
def unused_functions(folder: Path) -> set[tuple[str, str]]:
    """The module and the name of each public function that nothing in `folder` uses.

    An import in an `__init__.py` is no use: it only passes the name on. A text file is one,
    because the scripts of the idea library are such files; the list of tools itself is not.
    """
    written, used = set(), set()
    for path in folder.rglob("*"):
        inside = path.relative_to(folder)
        if path.suffix == ".py":
            tree = ast.parse(path.read_text(encoding="utf-8"))
            module = ".".join([folder.name, *inside.with_suffix("").parts])
            module = module.removesuffix(".__init__")
            for node in tree.body:
                if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                    written.add((module, node.name))
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    used.add(node.id)
                elif isinstance(node, ast.Attribute):
                    used.add(node.attr)
                elif isinstance(node, ast.ImportFrom) and path.name != "__init__.py":
                    used |= {one.name for one in node.names}
        elif path.suffix in {".md", ".toml", ".csv", ".html"} and inside.parts[0] != "tools":
            used |= set(re.findall(r"\w+", path.read_text(encoding="utf-8")))
    return {(m, name) for m, name in written if name not in used and not name.startswith("_")}


def without_an_entry(calls: set[tuple[str, str]], tools: list[Tool]) -> set[tuple[str, str]]:
    """The calls that no entry leads to, by its `call` or by a name in its prompt."""
    led = [pkgutil.resolve_name(t.call) for t in tools if not t.call.startswith("page:")]
    led += [resolved(*pair) for tool in tools for pair in names_from(tool)]
    return calls - {
        (one.__module__, one.__qualname__) for one in led if hasattr(one, "__qualname__")
    }


def missing(tools: list[Tool], *more: ModuleType) -> set[str]:
    """The names of the finished calls of ours, and of `more`, with no entry and no reason."""
    calls = finished_calls([*our_modules(), *more], tools)
    calls |= unused_functions(Path(alpha_terminal.__file__).parent)
    return {name for _, name in without_an_entry(calls, tools) - set(NO_ENTRY)}


def test_every_finished_call_has_an_entry_or_a_reason() -> None:
    tools = load_tools()
    assert missing(tools) == set()
    # A reason that nothing needs any more goes.
    calls = finished_calls(our_modules(), tools)
    calls |= unused_functions(Path(alpha_terminal.__file__).parent)
    assert set(NO_ENTRY) <= without_an_entry(calls, tools)
    assert {tool.call.partition(":")[0] for tool in tools} >= HELPERS


@pytest.mark.parametrize(
    ("gone", "said"),
    [
        ({"how-bad", "crisis-replay"}, {"how_bad"}),
        ({"all-versions"}, {"all_versions"}),
        ({"stress"}, {"stress"}),
        ({"why-losing"}, {"why_losing"}),
        ({"luck-check", "luck-without"}, {"luck_check"}),
        ({"how-bad"}, set()),
        ({"luck-check"}, set()),
    ],
    ids=lambda value: "+".join(sorted(value)) or "nothing",
)
def test_a_tool_that_left_the_list_is_noticed(gone: set[str], said: set[str]) -> None:
    tools = load_tools()
    assert gone <= {tool.id for tool in tools}
    assert missing([tool for tool in tools if tool.id not in gone]) == said


@pytest.mark.parametrize(("name", "said"), [("brand_new", {"brand_new"}), ("_brand_new", set())])
def test_a_new_module_with_a_reading_is_noticed(name: str, said: set[str]) -> None:
    module = ModuleType("alpha_terminal.brand_new")
    code = f"from alpha_terminal.text import Reading\ndef {name}(run: int) -> Reading: ..."
    exec(code, module.__dict__)
    assert missing(load_tools(), module) == said


def test_a_new_call_without_an_entry_is_noticed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(setup_lab, "brand_new", lambda: None, raising=False)
    monkeypatch.setattr(setup_lab, "__all__", [*setup_lab.__all__, "brand_new"])
    assert missing(load_tools()) == {"brand_new"}


def test_a_reason_holds_for_one_module_only() -> None:
    module = ModuleType("alpha_terminal.brand_new")
    exec("from alpha_terminal.text import Reading\ndef race() -> Reading: ...", module.__dict__)
    assert missing(load_tools(), module) == {"race"}


def test_a_function_that_nothing_uses_is_noticed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In a new module without an entry, also when it returns plain text."""
    code = "class Quoll: ...\ndef _quokka(): ...\ndef quokka(script: str) -> str: ...\n"
    extra = {
        "zoo_alone": {},
        "zoo_passed_on": {"__init__.py": "from zoo_passed_on.quokka import quokka\n"},
        "zoo_listed": {"tools/quokka.toml": 'call = "zoo_listed.quokka:quokka"\n'},
        "zoo_called": {"other.py": "from zoo_called import quokka\nquokka.quokka('')\n"},
        "zoo_in_a_script": {"library.toml": "code = 'print(quokka(1))'\n"},
    }
    found = {}
    for folder, files in extra.items():
        for name, text in {"quokka.py": code, **files}.items():
            path = tmp_path / folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        found[folder] = unused_functions(tmp_path / folder)
    unused = {name: {(f"{name}.quokka", "quokka")} for name in list(extra)[:3]}
    assert found == {**unused, "zoo_called": set(), "zoo_in_a_script": set()}

    monkeypatch.syspath_prepend(tmp_path)
    (tool,) = [t for t in load_tools() if t.id == "stress"]
    entry = tool.model_copy(update={"call": "zoo_alone.quokka:quokka", "prompt": "Go"})
    assert without_an_entry(found["zoo_alone"], [tool]) == found["zoo_alone"]
    assert without_an_entry(found["zoo_alone"], [entry]) == set()


def test_every_call_in_a_prompt_works() -> None:
    tools = load_tools()
    assert sum(len(WRITTEN.findall(tool.prompt)) for tool in tools) > 70
    assert [problem for tool in tools for problem in prompt_problems(tool)] == []


@pytest.mark.parametrize(
    ("id", "prompt", "said"),
    [
        (
            "candle-table",
            "Print candle_table(df, symbol) from alpha_terminal.setup_lab.",
            "too many",
        ),
        ("candle-table", 'Print candle_table(df, symbol="SPY").', ""),
        ("candle-table", "Print candle_table(df, symbol=.", "no closing bracket"),
        ("luck-check", "Print luck_chekk(run) from alpha_terminal.luck.", "luck_chekk"),
        ("luck-check", "Print luck_chekk(run, nothing=3).", "luck_chekk"),
        ("luck-check", "Print luck_check(run, nothing=3).", "nothing"),
        ("luck-check", "Print luck_check(run) from alpha_terminal.lukc.", "lukc"),
        ("teacher-ideas", "Use find_ideas(creator=...) from alpha_terminal.ideas.find.", ""),
        ("find-ideas", "Print find_ideas(creator=...) from alpha_terminal.ideas.find.", ""),
        ("lesson-costs", "Print lesson() from alpha_terminal.learn.", ""),
        ("follow-idea", "Use follow with challenger= from alpha_terminal.follow.", ""),
        ("follow-idea", "Use follow with chalenger= from alpha_terminal.follow.", "chalenger"),
        ("follow-idea", "Use folow with challenger= from alpha_terminal.follow.", "folow"),
    ],
)
def test_a_prompt_whose_call_does_not_work_is_noticed(id: str, prompt: str, said: str) -> None:
    (tool,) = [t for t in load_tools() if t.id == id]
    problems = prompt_problems(tool.model_copy(update={"prompt": prompt}))
    assert len(problems) == bool(said)
    assert said in "".join(problems)


@pytest.mark.parametrize(
    "call",
    [
        "alpha_terminal.setup_lab:scan_setup",
        "alpha_terminal.ideas.find:find_ideas",
        "alpha_terminal.ideas.find:run_idea",
        "alpha_terminal.kept:kept_since",
    ],
)
def test_the_prompt_of_a_call_the_rules_do_not_name_says_where_it_is(call: str) -> None:
    module, _, name = call.partition(":")
    prompts = [t.prompt for t in load_tools() if t.call == call]
    assert any(name in prompt and f"from {module}" in prompt for prompt in prompts)


def test_tool_lines_hold_every_function_and_no_page() -> None:
    tools = load_tools()
    shown = [t for t in tools if not t.call.startswith("page:") and t.group != "System"]
    groups = list(dict.fromkeys(tool.group for tool in shown))
    texts = [tool_lines(group) for group in groups]
    lines = "\n".join(texts).splitlines()
    in_order = [tool for group in groups for tool in shown if tool.group == group]
    assert len(lines) == len(shown)
    for tool, line in zip(in_order, lines, strict=True):
        module, _, name = tool.call.partition(":")
        assert line.startswith(f"{tool.group} | {tool.name} | {tool.what} | ")
        way = tool.way or f"from {module} import {name.partition('.')[0]}"
        assert line.endswith(f" | {way}")
    for inner in ("AlphaEngine", "sharpe_kit", "trial_readings"):
        assert inner not in "\n".join(lines)
    names = tool_lines()
    assert names.splitlines()[:-1] == [
        f"{group}: {'; '.join(tool.name for tool in shown if tool.group == group)}."
        for group in groups
    ]
    for text in (names, *texts):
        assert "Opens your Home board" not in text
        assert "page:" not in text
        assert "alpha_terminal.daily_scan" not in text
        # run_python answers in JSON, and their bridge cuts that answer at 20,000 characters.
        answer = {"exit_code": 0, "stdout": text, "stderr": "", "note": ""}
        assert len(json.dumps(answer)) < 20_000


def test_each_reading_a_way_names_is_in_the_answer_of_a_backtest(
    walk400: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "state"))
    ways = {tool.id: tool.way for tool in load_tools() if tool.way}
    named = {id: re.findall(r"alpha[A-Z]\w+", way) for id, way in ways.items()}
    assert {id for id, readings in named.items() if readings} == {
        "sharpe-range",
        "benchmarks",
        "split-reading",
        "look-ahead",
        "try-count",
    }
    assert {ways[id] for id, readings in named.items() if not readings} == {
        "the tool run_backtest",
        "the tool run_walkforward",
        "the tool run_montecarlo",
    }
    script = 'trades = [{"entry_i": i, "exit_i": i + 5} for i in range(5, len(df) - 6, 20)]'
    answer = AlphaEngine().run(script, walk400, "TEST", "1d", {"commission_pct": 0.1}).stats
    assert {name for readings in named.values() for name in readings} <= set(answer)


def test_a_group_is_found_in_any_case_and_an_unknown_one_shows_the_names() -> None:
    assert tool_lines(" test IT ") == tool_lines("Test it")
    said = tool_lines("Magic")
    assert said == f"There is no group named Magic.\n{tool_lines()}"


def test_a_word_that_names_no_group_finds_the_tools_that_hold_it() -> None:
    first, *lines = tool_lines("Hunt").splitlines()
    assert first == "There is no group named Hunt. These tools have the word in their id or name:"
    hunts = [t for t in load_tools() if "hunt" in t.id and not t.call.startswith("page:")]
    hunts = [t for t in hunts if t.group != "System"]
    assert len(hunts) >= 8
    for tool in hunts:
        assert any(line.startswith(f"{tool.group} | {tool.name} | ") for line in lines)
    assert set(lines) <= {line for t in hunts for line in tool_lines(t.group).splitlines()}
    for nothing in ("zebra", "-"):
        assert tool_lines(nothing) == f"There is no group named {nothing}.\n{tool_lines()}"
    # A word that nearly every tool holds must not push the first of them off the answer.
    many = tool_lines("a")
    assert many.startswith("There is no group named a. These tools have")
    assert len(json.dumps(many)) < 20_000
    assert "more tools have it; use a longer word." in many.splitlines()[-1]


def test_the_group_system_is_printed_when_it_is_asked_for_and_named_nowhere_else() -> None:
    lines = tool_lines("system").splitlines()
    assert lines == tool_lines("System").splitlines()
    assert all(line.startswith("System | ") for line in lines)
    (seed,) = [line for line in lines if line.startswith("System | Put the Home board back | ")]
    assert seed.endswith(" | from alpha_terminal.home.seed import seed_home")
    answer = {"exit_code": 0, "stdout": "\n".join(lines), "stderr": "", "note": ""}
    assert len(json.dumps(answer)) < 20_000
    assert "System:" not in tool_lines()


def test_every_command_has_an_entry(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["--help"])
    commands = re.search(r"\{([\w,-]+)\}", capsys.readouterr().out)[1].split(",")
    assert "seed-library" in commands
    # The entry of a command carries its name; only the report command has a longer one.
    wanted = {"report-pages" if name == "report" else name for name in commands}
    assert wanted <= {t.id for t in load_tools()}


def test_every_chart_indicator_of_ours_has_an_entry(client: TestClient) -> None:
    listed = {i["name"] for i in client.get("/api/indicators").json()}
    ours = {name for name in listed if name.startswith("alpha_")}
    assert {"alpha_swings", "alpha_flags"} <= ours  # one from each of our two chart modules
    calls = [t.call for t in load_tools() if t.call.startswith("alpha_terminal.chart_patterns")]
    assert ours == {call.partition(":")[2] for call in calls}


def test_saving_an_idea_and_listing_the_saved_ones_each_have_an_entry() -> None:
    tools = {t.call: t for t in load_tools()}
    for name in ("save_idea", "saved_ideas"):
        tool = tools[f"alpha_terminal.ideas.saved:{name}"]
        assert tool.group == "Follow it"
        # The rules do not name these functions, so the prompt has to.
        assert f"{name} from alpha_terminal.ideas.saved" in tool.prompt


def test_trading_a_setup_has_an_entry_that_names_the_call() -> None:
    tool = next(t for t in load_tools() if t.call == "alpha_terminal.setup_lab:trade_setup")
    assert tool.group == "Test it"
    assert "trade_setup from alpha_terminal.setup_lab" in tool.prompt


def test_the_library_prompt_names_the_command_that_writes_the_pages() -> None:
    tool = next(t for t in load_tools() if t.id == "seed-library")
    assert pkgutil.resolve_name(tool.call) is main
    assert "main from alpha_terminal.cli with ['seed-library']" in tool.prompt


@pytest.mark.parametrize(
    ("text", "said"),
    [
        (ENTRY.format(group="Magic", prompt="Go"), "group"),
        (ENTRY.format(group="Learn", prompt=""), "prompt"),
        (ENTRY.format(group="Learn", prompt="x" * 200), "prompt"),
        ("group = [", "cannot be read"),
    ],
    ids=["unknown-group", "no-prompt", "long-prompt", "not-toml"],
)
def test_a_wrong_tool_fails_with_a_sentence_that_names_its_file(
    tmp_path: Path, text: str, said: str
) -> None:
    (tmp_path / "broken.toml").write_text(text, encoding="utf-8")
    with pytest.raises(ToolsError, match=said) as error:
        load_tools(tmp_path)
    assert "broken.toml" in str(error.value)


def test_an_empty_folder_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ToolsError, match="no tools"):
        load_tools(tmp_path)


def test_the_status_file_is_returned_as_it_is(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "status.json"
    path.write_text('{"written": "2026-12-27T01:00:00Z", "jobs": {"scan": "waiting"}}')
    monkeypatch.setenv("ALPHA_SYSTEM_STATUS", str(path))
    res = client.get("/api/alpha/system")
    assert res.status_code == 200
    assert res.json() == {"written": "2026-12-27T01:00:00Z", "jobs": {"scan": "waiting"}}


def test_no_status_is_one_plain_sentence(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for value in (None, "", str(tmp_path / "gone.json")):
        if value is not None:
            monkeypatch.setenv("ALPHA_SYSTEM_STATUS", value)
        res = client.get("/api/alpha/system")
        assert (res.status_code, res.json()) == (404, {"detail": NOT_SET_UP})


@pytest.mark.parametrize("text", ["{", "[1]"])
def test_a_damaged_status_file_says_so(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    path = tmp_path / "status.json"
    path.write_text(text)
    monkeypatch.setenv("ALPHA_SYSTEM_STATUS", str(path))
    res = client.get("/api/alpha/system")
    assert res.status_code == 500
    assert "cannot be read" in res.json()["detail"]


def test_scan_and_backup_each_start_once(client: TestClient, ops, tmp_path: Path) -> None:
    for action in ("scan", "backup"):
        res = client.post(RUN, json={"action": action}, headers=OWN_PAGE)
        assert (res.status_code, res.json()) == (200, {"started": action})
        again = client.post(RUN, json={"action": action}, headers=OWN_PAGE)
        assert again.status_code == 409
    wait_for(lambda: len(ops()) == 2)
    rows = [line.split() for line in ops()]
    assert sorted(row[:2] for row in rows) == [["1", "backup"], ["1", "scan"]]
    # Both still run, each at the head of a process group of its own.
    assert all(os.getpgid(int(pid)) == int(pid) for _, _, pid in rows)

    # When the run has ended, the same button works again.
    (tmp_path / "go").touch()
    wait_for(lambda: client.post(RUN, json={"action": "scan"}, headers=OWN_PAGE).status_code == 200)
    wait_for(lambda: len(ops()) == 3)


def test_the_status_says_how_a_started_job_ended(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, program = tmp_path / "status.json", tmp_path / "ops"
    path.write_text('{"version": "a"}')
    monkeypatch.setenv("ALPHA_SYSTEM_STATUS", str(path))
    # The scan ends when `go` exists, with the exit code in it; the backup ends at once.
    program.write_text(
        f'#!/bin/sh\n[ "$1" = backup ] && exit 0\nn=0\n'
        f'while [ ! -s "{tmp_path}/go" ] && [ $n -lt 200 ]; do sleep 0.05; n=$((n+1)); done\n'
        f'exit "$(cat "{tmp_path}/go")"\n'
    )
    program.chmod(0o755)
    monkeypatch.setenv("ALPHA_OPS", str(program))

    def answer() -> dict:
        return client.get("/api/alpha/system").json()

    assert answer() == {"version": "a"}
    for action in ("scan", "backup"):
        assert client.post(RUN, json={"action": action}, headers=OWN_PAGE).status_code == 200
    wait_for(lambda: answer()["started"]["backup"]["state"] != "running")
    running, ended = {"state": "running", "lines": []}, {"state": "ended", "lines": []}
    assert answer() == {"version": "a", "started": {"scan": running, "backup": ended}}
    (tmp_path / "go").write_text("1")
    wait_for(lambda: answer()["started"]["scan"]["state"] != "running")
    assert answer()["started"] == {"scan": {"state": "failed", "lines": []}, "backup": ended}

    # Without a status file the answer is the one sentence, whatever was started.
    path.unlink()
    res = client.get("/api/alpha/system")
    assert (res.status_code, res.json()) == (404, {"detail": NOT_SET_UP})


@pytest.fixture
def scan(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[[str], dict]:
    """Starts a scan by a program with this shell text, waits for its end and gives the answer."""
    status, program = tmp_path / "status.json", tmp_path / "ops"
    status.write_text("{}")
    monkeypatch.setenv("ALPHA_SYSTEM_STATUS", str(status))
    monkeypatch.setenv("ALPHA_OPS", str(program))

    def run(text: str) -> dict:
        program.write_text(f"#!/bin/sh\n{text}\n")
        program.chmod(0o755)
        assert client.post(RUN, json={"action": "scan"}, headers=OWN_PAGE).status_code == 200

        def answer() -> dict:
            return client.get("/api/alpha/system").json()["started"]["scan"]

        wait_for(lambda: answer()["state"] != "running")
        return answer()

    return run


def test_a_scan_that_did_nothing_gives_its_own_words_and_not_done(scan) -> None:
    said = "a scan is already running"
    assert scan(f"echo '{said}'") == {"state": "ended", "lines": [said]}
    assert (state_dir() / "system-scan.txt").read_text() == f"{said}\n"


def test_a_failed_run_gives_the_last_three_lines_of_both_streams(scan) -> None:
    text = "echo one; echo two >&2; echo; echo three; echo four >&2; exit 1"
    assert scan(text) == {"state": "failed", "lines": ["two", "three", "four"]}


def test_a_long_line_is_cut_at_200_characters(scan) -> None:
    assert scan(f"echo {'x' * 500}")["lines"] == ["x" * 200]


def test_a_run_that_prints_nothing_does_not_show_the_lines_of_the_last_one(scan) -> None:
    assert scan("echo first")["lines"] == ["first"]
    assert scan("exit 0") == {"state": "ended", "lines": []}


def test_an_older_run_that_still_prints_stays_out_of_the_new_output(scan, tmp_path: Path) -> None:
    # As after a restart of the terminal: it knows nothing of the older run, which goes on.
    wait = f'while [ ! -e "{tmp_path}/go" ]; do sleep 0.02; done'
    late = f'({wait}; echo old; touch "{tmp_path}/said") &'
    assert scan(late)["lines"] == []
    assert scan("echo new")["lines"] == ["new"]
    (tmp_path / "go").touch()
    wait_for((tmp_path / "said").exists)
    assert (state_dir() / "system-scan.txt").read_text() == "new\n"


def test_an_output_file_that_cannot_be_written_starts_nothing(
    client: TestClient, ops, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "file").touch()
    monkeypatch.setenv("ALPHA_TERMINAL_STATE_DIR", str(tmp_path / "file"))
    res = client.post(RUN, json={"action": "scan"}, headers=OWN_PAGE)
    assert res.status_code == 503
    assert "system-scan.txt cannot be written" in res.json()["detail"]
    assert ops() == []


@pytest.mark.parametrize(
    "body",
    ['{"action": "scan; rm"}', '{"action": "stop"}', '{"action": ["scan"]}', "{}", "[]", "scan"],
)
def test_any_other_word_starts_nothing(client: TestClient, ops, body: str) -> None:
    res = client.post(RUN, content=body, headers=OWN_PAGE)
    assert res.status_code == 400
    assert ops() == []
    # The fake would have been running now, had anything been started.
    assert client.post(RUN, json={"action": "scan"}, headers=OWN_PAGE).status_code == 200


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "https://evil.example"},
        {"Origin": "http://127.0.0.1:3000", "Sec-Fetch-Site": "same-site"},
        {"Sec-Fetch-Site": "cross-site"},
    ],
    ids=["other-site", "other-port", "cross-site"],
)
def test_another_page_starts_nothing(client: TestClient, ops, headers: dict) -> None:
    assert client.post(RUN, json={"action": "scan"}, headers=headers).status_code == 403
    assert ops() == []
    # Not 409: no run of a scan was started above.
    assert client.post(RUN, json={"action": "scan"}, headers=OWN_PAGE).status_code == 200


def test_the_hosted_page_starts_nothing(ops, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LSE_TERMINAL_HOSTED", "1")
    hosted = TestClient(build_app(), base_url="http://127.0.0.1")
    res = hosted.post(RUN, json={"action": "scan"}, headers=OWN_PAGE)
    assert res.status_code == 403
    assert res.json() == {"detail": "This is not available in the hosted terminal."}
    assert ops() == []


def check_every_write_is_guarded(app: FastAPI) -> None:
    wanted = {guard.dependency for guard in write_guards(app)}
    assert len(wanted) == 2
    seen = 0
    for route in app.routes:
        path = getattr(route, "path", "")
        methods = getattr(route, "methods", None)
        # A mount or a socket names no methods, so it may write too.
        if not path.startswith("/api/alpha/") or (methods and methods <= {"GET", "HEAD"}):
            continue
        seen += 1
        found = {needed.dependency for needed in getattr(route, "dependencies", [])}
        assert wanted <= found, (
            f"{path} can write and is not guarded: give the route "
            "dependencies=write_guards(app) from alpha_terminal.alpha_panel."
        )
    assert seen, "no route of ours that writes was found"


def test_every_route_of_ours_that_writes_has_both_guards() -> None:
    check_every_write_is_guarded(build_app())


@pytest.mark.parametrize("kept", [slice(0, 0), slice(0, 1), slice(1, 2)], ids=["none", "1", "2"])
def test_a_write_route_that_misses_a_guard_is_found(kept: slice) -> None:
    app = build_app()
    guards = write_guards(app)[kept]
    app.add_api_route("/api/alpha/made-up", lambda: {}, methods=["POST"], dependencies=guards)
    with pytest.raises(AssertionError, match=r"/api/alpha/made-up .*write_guards"):
        check_every_write_is_guarded(app)


def test_without_the_program_the_buttons_say_so(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    res = client.post(RUN, json={"action": "scan"}, headers=OWN_PAGE)
    assert res.status_code == 503
    assert res.json()["detail"] == "Scan and backup are not set up here."
    monkeypatch.setenv("ALPHA_OPS", str(tmp_path / "gone"))
    res = client.post(RUN, json={"action": "scan"}, headers=OWN_PAGE)
    assert res.status_code == 503
    assert "could not be started" in res.json()["detail"]
