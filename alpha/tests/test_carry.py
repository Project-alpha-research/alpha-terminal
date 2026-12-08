"""ALPHA's statistics packages arrive unchanged, and they load in this environment.

The engine we build next stands on `alpha_core` and `alpha_validation`. These cases prove the
carry is installed and importable, so a broken lock or a missing dependency fails here, in one
named place, and not deep inside an engine test.

Four modules need `statsmodels` or `ruptures`, which sit in `alpha-validation`'s optional extra
`full`. We do not install it: nothing we call needs those modules, and the extra is heavy. The
test accepts only that exact missing name, so any other import error still fails.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import pkgutil
from datetime import UTC, datetime

import pytest

import alpha_core
import alpha_validation

# Measured 2026-12-08: these four, and no other module, import a package of the extra `full`.
NEEDS_EXTRA_FULL = {"attribution", "factor_attribution", "regimes", "changepoints"}
EXTRA_FULL_PACKAGES = {"statsmodels", "ruptures"}


def _modules(package: object) -> list[str]:
    return sorted(
        f"{package.__name__}.{info.name}"  # type: ignore[attr-defined]
        for info in pkgutil.iter_modules(package.__path__)  # type: ignore[attr-defined]
    )


def _split(names: list[str]) -> tuple[list[str], list[str]]:
    heavy = [n for n in names if n.rsplit(".", 1)[1] in NEEDS_EXTRA_FULL]
    return [n for n in names if n not in heavy], heavy


PLAIN = sum((_split(_modules(p))[0] for p in (alpha_core, alpha_validation)), [])
HEAVY = sum((_split(_modules(p))[1] for p in (alpha_core, alpha_validation)), [])


@pytest.mark.parametrize("name", PLAIN)
def test_every_carried_module_imports(name: str) -> None:
    importlib.import_module(name)


def test_the_four_extra_full_modules_are_all_found() -> None:
    assert {n.rsplit(".", 1)[1] for n in HEAVY} == NEEDS_EXTRA_FULL


@pytest.mark.parametrize("name", HEAVY)
def test_a_module_of_the_extra_full_imports_or_misses_only_that_extra(name: str) -> None:
    try:
        importlib.import_module(name)
    except ModuleNotFoundError as error:
        assert error.name in EXTRA_FULL_PACKAGES


def test_the_reserved_period_starts_on_2024_01_01() -> None:
    from alpha_core.reserve import RESERVED_INSTANT

    assert datetime(2024, 1, 1, tzinfo=UTC) == RESERVED_INSTANT


@pytest.mark.parametrize("distribution", ["alpha-core", "alpha-validation"])
def test_both_packages_are_installed_as_workspace_members(distribution: str) -> None:
    assert importlib.metadata.version(distribution) == "1.0.0"
