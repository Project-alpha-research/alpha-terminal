"""Our engine's own readings, its JSON shape, its thread safety and its place in the registry.

The numbers equal theirs (see oracles/test_engine_differential.py); this file tests what we add:
the `alpha*` readings, the extra `alpha` key in the JSON, and that the terminal's registry hands
out our engine under the name `python`.
"""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import alpha_terminal.engine
from alpha_terminal.engine.runner import AlphaEngine
from lse_terminal.backtest.contract import BacktestResult
from lse_terminal.backtest.runner import PythonRunner
from lse_terminal.engine.server import create_app
from test_engine_differential import DIFF_OPTIONS, DIFF_SCRIPT, daily_3y


def ours():
    return AlphaEngine().run(DIFF_SCRIPT, daily_3y(), "T", "1d", options=DIFF_OPTIONS)


def test_the_readings_name_the_engine_and_the_bars_it_used() -> None:
    stats = ours().stats
    assert stats["alphaEngine"] == "ALPHA honest"
    assert stats["alphaEngineVersion"] == alpha_terminal.engine.ENGINE_VERSION
    assert stats["alphaBarsFrom"] == "2020-01-01 00:00"
    assert stats["alphaBarsTo"] == "2022-12-31 00:00"
    assert stats["alphaBarCount"] == 1096
    assert "Split reading," in stats["alphaNotes"]


def test_every_alpha_reading_is_a_flat_scalar() -> None:
    readings = {k: v for k, v in ours().stats.items() if k.startswith("alpha")}
    assert readings
    for key, value in readings.items():
        assert isinstance(value, str | int | float), key
        assert not isinstance(value, bool), key
        assert not isinstance(value, float) or math.isfinite(value), key


def test_to_json_has_the_alpha_key_and_every_key_of_theirs() -> None:
    theirs = PythonRunner().run(DIFF_SCRIPT, daily_3y(), "T", "1d", options=DIFF_OPTIONS)
    shown = ours().to_json()
    assert isinstance(shown["alpha"], dict)
    assert set(BacktestResult.to_json(theirs)) <= set(shown)


def test_the_json_has_no_nan_or_infinity() -> None:
    json.dumps(ours().to_json(), allow_nan=False)


def test_one_instance_serves_eight_threads_without_keeping_state() -> None:
    engine = AlphaEngine()
    before = dict(vars(engine))
    script = 'trades = [{"entry_i": 1, "exit_i": 3}]'

    def run(k: int):
        window = daily_3y().iloc[k * 100 : k * 100 + 50]
        first = datetime.fromtimestamp(int(window["ts"].iloc[0]), UTC).strftime("%Y-%m-%d %H:%M")
        return first, engine.run(script, window, "T", "1d").stats["alphaBarsFrom"]

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(run, range(8)))
    for expected, got in results:
        assert got == expected
    assert vars(engine) == before


def test_monte_carlo_keeps_the_shape_of_theirs() -> None:
    args = (DIFF_SCRIPT, daily_3y())
    kwargs = {"runs": 50, "seed": 3, "options": DIFF_OPTIONS}
    theirs = PythonRunner().montecarlo(*args, **kwargs)
    mine = AlphaEngine().montecarlo(*args, **kwargs)
    for key, value in theirs.items():
        assert key in mine
        assert type(mine[key]) is type(value), key


def test_walk_forward_keeps_the_shape_of_theirs() -> None:
    # The loop variable of DIFF_SCRIPT is `k`, so the knob needs another name.
    script = 'hold = int(params.get("hold", 10))\n' + DIFF_SCRIPT.replace("i + 10", "i + hold")
    kwargs = {"folds": 2, "train": 0.7, "options": DIFF_OPTIONS}
    theirs = PythonRunner().walkforward(script, daily_3y(), {"hold": "5,10"}, **kwargs)
    mine = AlphaEngine().walkforward(script, daily_3y(), {"hold": "5,10"}, **kwargs)
    assert set(theirs) <= set(mine)
    assert isinstance(mine["folds"], list)
    assert len(mine["folds"]) == len(theirs["folds"])
    for fold in mine["folds"]:
        assert all(key in fold for key in theirs["folds"][0])


def test_name_and_title() -> None:
    engine = AlphaEngine()
    assert (engine.name, engine.title) == ("python", "Python (ALPHA honest)")


def test_the_registry_hands_out_our_engine_under_the_name_python() -> None:
    # Needs the entry point `alpha-honest`, which exists once the project is installed again.
    app = create_app()
    assert isinstance(app.state.registry.engine("python"), AlphaEngine)
    assert app.state.registry.plugin_errors == []
