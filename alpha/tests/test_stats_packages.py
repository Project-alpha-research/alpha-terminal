"""The five approved statistics packages are here, they work, and starting the terminal stays light.

The owner approved exactly these five for the main environment, so their versions are named here a
second time: a silent change in `pyproject.toml` fails. The packages are imported inside the tests,
so that a missing one fails its own tests and not the whole file.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

APPROVED = {
    "statsmodels==0.15.0",
    "ruptures==1.1.10",
    "arch==8.0.0",
    "exchange-calendars==4.13.4",
    "itables==2.9.2",
}
NOT_APPROVED = {"scikit-learn", "quantstats-lumi", "matplotlib"}


@pytest.mark.parametrize("name", ["attribution", "factor_attribution", "regimes", "changepoints"])
def test_the_module_imports(name: str) -> None:
    importlib.import_module(f"alpha_validation.{name}")


def test_factor_attribution_finds_two_planted_slopes() -> None:
    from alpha_validation.factor_attribution import factor_attribution

    r = np.random.default_rng(1)
    spy = r.normal(0.0004, 0.011, 2520)
    other = r.normal(0.0001, 0.006, 2520)
    found = factor_attribution(
        0.8 * spy + 0.3 * other,
        np.column_stack([spy, other]),
        periods_per_year=252,
        factor_names=["spy", "other"],
    )
    slopes = {row["name"]: row["beta"] for row in found["factors"]}
    assert slopes == pytest.approx({"spy": 0.8, "other": 0.3}, abs=1e-9)
    assert found["alpha_per_period"] == pytest.approx(0.0, abs=1e-9)
    assert found["residual_std"] == pytest.approx(0.0, abs=1e-9)


def test_change_points_finds_the_day_the_mean_moved() -> None:
    from alpha_validation.changepoints import change_points

    level = np.repeat([0.0, 1.0], 300)
    noise = np.random.default_rng(1).normal(0, 0.1, 600)
    breaks = change_points(level + noise, model="l2")["breaks"]
    assert len(breaks) == 1
    assert abs(breaks[0] - 300) <= 5


def test_arch_fits_a_volatility_model() -> None:
    from arch import arch_model

    returns = np.random.default_rng(1).normal(0, 1.0, 1000)
    fitted = arch_model(returns).fit(disp="off")
    assert np.isfinite(fitted.params).all()
    # The returns were made with a volatility of 1 on every day.
    assert np.mean(fitted.conditional_volatility) == pytest.approx(1.0, abs=0.1)


def test_the_us_calendar_knows_a_holiday_and_an_early_close() -> None:
    import exchange_calendars

    calendar = exchange_calendars.get_calendar("XNYS")
    assert not calendar.is_session("2026-12-25")
    assert calendar.is_session("2026-11-27")
    assert pd.Timestamp("2026-11-27") in calendar.early_closes


def test_itables_writes_a_table_without_a_connection() -> None:
    import itables

    frame = pd.DataFrame({"market": ["AAA", "BBB"], "close": [1.5, 2.5]})
    html = itables.to_html_datatable(frame, connected=False)
    assert "<table" in html
    assert "market" in html


def test_starting_the_terminal_loads_none_of_the_five() -> None:
    code = (
        "import sys, alpha_terminal.launcher\n"
        "heavy = {'statsmodels', 'ruptures', 'arch', 'exchange_calendars', 'itables'}\n"
        "print(sorted(heavy & set(sys.modules)))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


def test_our_package_names_the_five_and_nothing_that_was_not_approved() -> None:
    needs = set(importlib.metadata.requires("alpha-terminal") or [])
    assert needs >= APPROVED
    names = {re.split(r"[^\w.-]", need, maxsplit=1)[0].lower() for need in needs}
    assert not names & NOT_APPROVED
