"""The learning bot run for real on made-up prices, in the lab; skipped where the lab is missing.

`test_bot_market.py` holds everything about its market that needs no engine.
"""

from __future__ import annotations

import subprocess

import numpy as np
import pytest
from alpha_terminal.lab import LAB_FOLDER, lab_installed, lab_python, run_lab

pytestmark = pytest.mark.skipif(not lab_installed(), reason="the lab is not installed here")
FUNDS, COST = 8, 0.001
LEARN, READ = np.arange(252, 1200, 5), np.arange(1500, 2490, 5)


def fair_prices(days: int = 2500, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Opens and closes that nobody can earn from: the mean return of every step is 0."""
    spread = np.tile([0.004, 0.01], days)[:, None]  # the night, then the day
    steps = np.random.default_rng(seed).normal(0, 1, (2 * days, FUNDS)) * spread
    path = 50 * np.exp(np.cumsum(steps - spread**2 / 2, axis=0))
    return path[::2], path[1::2]


def bots(steps: int, seeds: list[int], seconds: float = 800) -> list[dict]:
    opened, close = fair_prices()
    payload = {"opened": opened, "close": close, "learn": LEARN, "read": READ, "cost": COST,
               "every": 5, "steps": steps, "seeds": seeds, "threads": 4,
               "seconds": seconds}  # fmt: skip
    return run_lab("bot_test", payload, 850)["runs"]


def test_the_environment_passes_the_check_of_stable_baselines3() -> None:
    code = """
import numpy as np
from bot_market import Market
from bot_test import learning_env
from stable_baselines3.common.env_checker import check_env
steps = np.random.default_rng(3).normal(0, 0.01, (900, 8))
close = 50 * np.exp(np.cumsum(steps, axis=0))
env = learning_env(Market(close, close, 0.001), np.arange(252, 800, 5))
assert env.action_space.shape == (9,) and env.observation_space.shape == (41,)
check_env(env)
for seed in range(20):
    env.reset(seed=seed)
    ends = [env.step(env.action_space.sample())[2:4] for _ in range(52)]
    assert ends == [(False, False)] * 51 + [(False, True)]
    assert env.t <= 797 + 5
"""
    done = subprocess.run(
        [str(lab_python()), "-c", code], cwd=LAB_FOLDER, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr[-2000:]


def test_a_short_run_ends_and_the_same_seed_gives_the_same_weights() -> None:
    first, again = bots(2_000, [3, 3])
    assert first["seed"] == again["seed"] == 3
    assert first["weights"].shape == (len(READ), FUNDS + 1)
    assert (first["weights"] > 0).all()
    np.testing.assert_allclose(first["weights"].sum(axis=1), 1)
    np.testing.assert_array_equal(first["weights"], again["weights"])


def test_when_the_time_is_used_up_each_seed_is_named() -> None:
    assert bots(2_000, [0, 1], seconds=0) == [
        {"seed": seed, "missing": "the time was used up"} for seed in (0, 1)
    ]


def test_on_fair_prices_the_bots_do_not_beat_cash(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cash earns 0. The error is taken over the steps, because the five bots share one history:
    their distance from each other would not show the luck of that history."""
    monkeypatch.syspath_prepend(LAB_FOLDER)
    from bot_market import Market

    market = Market(*fair_prices(), COST)
    runs = bots(20_000, [0, 1, 2, 3, 4])
    assert [run["seed"] for run in runs if "weights" in run] == [0, 1, 2, 3, 4]
    earned = np.mean([market.walk(READ, run["weights"])[0] - 1 for run in runs], axis=0)
    assert earned.mean() <= 2 * earned.std(ddof=1) / np.sqrt(len(earned))
