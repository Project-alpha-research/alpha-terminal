"""The `[run]` table of a library record: what is refused when it is loaded, and its page lines."""

from __future__ import annotations

from pathlib import Path

import alpha_terminal.ideas.library as library
import numpy as np
import pandas as pd
import pytest
from alpha_terminal.ideas.library import LibraryError, find_record, library_page, load_records
from alpha_terminal.setup_lab.controls import separate_matches

HEAD = """id = "my-idea"
name = "My idea"
year_published = 2001
market = "us-equities"
idea = "i"
mechanism_claimed = "m"
data_needed = ["daily prices"]
direction = "long"
holding_clock = "weeks"
decay_evidence = "none"
can_test_today = "yes - daily bars."

[source]
authors = "A"
year = 2001
title = "T"
venue = "V"
url = "https://example.org"
"""


def with_run(way: str, code: str, more: str = "") -> str:
    return (
        f'{HEAD}\n[run]\nrule = "r"\ndiffers = "d"\nrun_with = "{way}"\ndata_held = "yes"\n'
        f"data_note = \"n\"\n{more}code = '''\n{code}\n'''\n"
    )


@pytest.fixture()
def load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(library, "PUBLISHED_DIR", tmp_path)

    def one(text: str) -> library.Record:
        (tmp_path / "my-idea.toml").write_text(text, encoding="utf-8")
        (record,) = load_records("checked")
        return record

    return one


def test_a_record_without_the_table_has_no_run(load) -> None:
    assert load(HEAD).run is None


@pytest.mark.parametrize(
    ("way", "code"),
    [
        ("setup_lab", "def rule(df):\n    return df.close > 1"),
        ("panel_test", "def factor(p):\n    return p.close"),
        ("sweep", "trades = []"),
        ("sweep", "trades, entry = [], None"),
        ("sweep", "if len(df) > 5:\n    trades = []"),
    ],
)
def test_code_with_the_needed_name_loads(load, way: str, code: str) -> None:
    run = load(with_run(way, code)).run
    assert run.code.strip() == code
    assert (run.markets, run.warmup, run.horizon) == ([], 0, None)


@pytest.mark.parametrize("arguments", ["df, version", "df, *, version=10"])
def test_a_list_of_versions_keeps_each_kind_of_value(load, arguments: str) -> None:
    code = f"def rule({arguments}):\n    return df.close > version"
    for said, versions in (("[10, 5]", [10, 5]), ('[0.5, 2, "wide"]', [0.5, 2, "wide"])):
        run = load(with_run("setup_lab", code, f"versions = {said}\n")).run
        assert run.versions == versions
        assert [type(v) for v in run.versions] == [type(v) for v in versions]


def test_the_family_and_the_versions_stand_on_the_page(load) -> None:
    code = "def rule(df, version):\n    return df.close > version"
    more = 'family = "setups"\nversions = [10, 5]\n'
    page = library_page(load(with_run("setup_lab", code, more)))
    assert "\n\nKind of idea: setups\n\nVersions: 10, 5\n\n" in page
    page = library_page(load(with_run("setup_lab", code)))
    assert "Kind of idea" not in page
    assert "Versions" not in page


def test_five_records_have_a_family() -> None:
    families = {
        "moving-average-trend": "trend",
        "52-week-high": "ranking",
        "short-term-reversal": "ranking",
        "max-daily-return": "ranking",
        "high-volume-premium": "setups",
    }
    assert {name: find_record(name).run.family for name in families} == families


def test_loading_never_runs_the_code(load) -> None:
    load(with_run("sweep", "trades = []\nraise SystemExit(3)"))


@pytest.mark.parametrize(
    ("text", "said"),
    [
        (with_run("sweep", "trades = ["), "does not parse"),
        (with_run("setup_lab", "def factor(p):\n    return p"), "function named rule"),
        (with_run("setup_lab", "class A:\n    def rule(df): ..."), "function named rule"),
        (with_run("panel_test", "factor = 1"), "function named factor"),
        (with_run("sweep", "trade = []"), "assign the name trades"),
        (with_run("sweep", "def f():\n    trades = []"), "assign the name trades"),
        (with_run("sweep", "trades = []", "typo = 1\n"), "typo"),
        (with_run("sweep", "trades = []", "warmup = -1\n"), "warmup"),
        (with_run("other", "trades = []"), "run_with"),
        (with_run("sweep", "trades = []", 'family = "luck"\n'), "family"),
        (with_run("sweep", "trades = []", "versions = [1]\n"), "only a setup_lab record"),
        (with_run("panel_test", "def factor(p): ...", "versions = [1]\n"), "only a setup_lab"),
        (with_run("setup_lab", "def rule(df): ...", "versions = [1]\n"), "argument version"),
        (with_run("setup_lab", "def rule(df, version): ...", "versions = [true]\n"), "versions"),
        (with_run("setup_lab", "def rule(df, version): ...", "versions = 1\n"), "versions"),
    ],
)
def test_a_wrong_table_is_one_plain_error_that_names_the_file(load, text: str, said: str) -> None:
    with pytest.raises(LibraryError, match=r"^The library record my-idea\.toml is not valid") as e:
        load(text)
    assert said in str(e.value)


def test_the_page_shows_how_to_run_a_record_with_code() -> None:
    page = library_page(find_record("moving-average-trend"))
    for text in (
        "200-bar average",
        "our version",
        "The prices hold no dividends, so a fund that pays much, such as TLT, "
        "looks worse than it was",
        'run_idea("moving-average-trend")',
    ):
        assert text in page


def test_the_page_of_a_record_without_code_has_no_run_line() -> None:
    assert "run_idea" not in library_page(find_record("accruals"))


def test_a_deeper_fall_can_have_more_matches_and_the_page_says_so() -> None:
    record = find_record("bounce-after-a-fall")
    space: dict = {}
    exec(record.run.code, space)
    closes = [100.0] * 60 + [94.0, 89.0] + [94.0] * 11 + [89.0] + [94.0] * 60
    df = pd.DataFrame({"close": closes})
    days = {v: np.flatnonzero(space["rule"](df, version=v)).tolist() for v in (5, 10)}
    assert days == {5: list(range(60, 79)), 10: [61, 73]}
    assert separate_matches(days[5]) == [60]
    assert separate_matches(days[10]) == [61, 73]
    page = library_page(record)
    assert "Matches within 10 bars of the one before count as one, the first." in page
    assert "can have more matches" in page
