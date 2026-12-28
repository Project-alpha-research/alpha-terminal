"""ALPHA's statistics packages arrive unchanged, and they load in this environment.

The engine we build next stands on `alpha_core` and `alpha_validation`. These cases prove the
carry is installed and importable, so a broken lock or a missing dependency fails here, in one
named place, and not deep inside an engine test.

Four modules need `statsmodels` or `ruptures`. Our own `pyproject.toml` names these two, and `arch`,
one by one. We do not install the extra `full` of `alpha-validation`, which holds them too: our own
file names their exact versions. Every module must import.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import pkgutil
import re

import pytest

import alpha_core
import alpha_validation

# Measured 2026-12-08: these four, and no other module, import `statsmodels` or `ruptures`.
NEEDS_STATS_PACKAGES = {"attribution", "factor_attribution", "regimes", "changepoints"}


def _modules(package: object) -> list[str]:
    return sorted(
        f"{package.__name__}.{info.name}"  # type: ignore[attr-defined]
        for info in pkgutil.iter_modules(package.__path__)  # type: ignore[attr-defined]
    )


MODULES = _modules(alpha_core) + _modules(alpha_validation)


@pytest.mark.parametrize("name", MODULES)
def test_every_carried_module_imports(name: str) -> None:
    importlib.import_module(name)


def test_the_four_modules_that_need_the_stats_packages_are_all_found() -> None:
    assert {f"alpha_validation.{name}" for name in NEEDS_STATS_PACKAGES} <= set(MODULES)


@pytest.mark.parametrize("distribution", ["alpha-core", "alpha-validation"])
def test_both_packages_are_installed_as_workspace_members(distribution: str) -> None:
    assert importlib.metadata.version(distribution) == "1.0.0"


def test_the_statistics_package_offers_only_what_it_holds_and_asks_for_no_plotting() -> None:
    missing = [name for name in alpha_validation.__all__ if not hasattr(alpha_validation, name)]
    assert missing == []
    needs = importlib.metadata.requires("alpha-validation") or []
    names = {re.split(r"[^\w.-]", need, maxsplit=1)[0].lower() for need in needs}
    assert "numpy" in names
    assert not names & {"quantstats-lumi", "matplotlib"}
