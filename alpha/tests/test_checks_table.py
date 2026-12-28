"""The table of worries: whole, plain, and searched the same way each time."""

from __future__ import annotations

from dataclasses import replace

import pytest
from alpha_terminal.checks import COST_RANK, exists, search, shown, table
from alpha_terminal.reports.words import FORBIDDEN_WORDS


def test_the_table_is_whole_and_plain() -> None:
    checks = table()
    assert len({check.id for check in checks}) == len(checks)
    for check in checks:
        assert check.cost in COST_RANK
        assert check.fits in ("run", "setup", "any")
        assert check.call.startswith(f"{check.function}(")
        assert all((check.words, check.cause, check.reason, check.starts))
        said = f"{check.words} {check.cause} {check.reason}".casefold().split()
        assert not set(said) & set(FORBIDDEN_WORDS)
        compile(check.code(12), check.id, "exec")


@pytest.mark.parametrize(
    ("said", "first"),
    [
        ("I think it only works in bull markets", "bull-or-bear"),
        ("fees eat my profit", "cost-fragile"),
        ("how deep can it fall", "deep-fall"),
        ("was I just lucky", "lucky-trades"),
        ("is it only the market going up", "just-the-market"),
        ("why did it lose in spring", "losing"),
        ("what changed between the two", "two-runs"),
        ("how much should I bet", "bet-size"),
        ("where should my stop be", "stop-place"),
        ("does it depend on the exact settings", "exact-settings"),
        ("too good to be true", "read-the-future"),
        ("does the setup work on other markets", "other-markets-setup"),
    ],
)
def test_plain_words_find_the_check(said: str, first: str) -> None:
    # The whole table, so this holds whichever orders have landed.
    assert search(said, table())[0].id == first


def test_words_that_mean_nothing_find_nothing() -> None:
    assert search("asdf", table()) == []
    assert search("is it", table()) == []


def test_a_call_that_is_not_built_is_not_shown() -> None:
    first = table()[0]
    built = replace(first, module="alpha_terminal.sweep", function="sweep")
    assert exists(built)
    assert not exists(replace(built, function="no_such_call"))
    assert not exists(replace(built, module="alpha_terminal.no_such_module"))
    assert not exists(replace(built, module="no_such_package.part"))
    assert shown([built, replace(built, function="no_such_call")]) == [built]
