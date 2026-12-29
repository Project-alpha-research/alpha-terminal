"""Lab program: a bot learns to split money over funds, then decides on days it has never seen.

It is started by `alpha_terminal.lab.run_lab("bot_test", ...)`. The bot is PPO of Stable-Baselines3
with its own default settings, the agent that FinRL wraps too; the market is ours
(`bot_market.py`), because FinRL fills at the same close that it reads. Nothing is tuned here, so
nothing is chosen by a result. One seed is one bot: how far the bots of different seeds lie apart
shows how much of a result is the luck of learning.

The engines are loaded where they are used, so a lab without them can still say which is missing.

Payload: `opened` and `close` as (days, funds), `learn` and `read` (decision days as row numbers),
`cost`, `every`, `steps`, `seeds`, `threads` and `seconds`. Answer: `runs`, one entry a seed, with
`seed` and `weights` (read days, funds and cash), or with `missing`, why it was not run.
"""

from __future__ import annotations

import importlib.util
import time
from typing import TYPE_CHECKING

import numpy as np
from bot_market import Market
from lab_io import ProgramError, serve

if TYPE_CHECKING:
    import gymnasium

EPISODE = 52  # decisions, about a year
STEPS, SEEDS, THREADS = 60_000, (0, 1, 2, 3, 4), 4
NEEDS = ("torch", "gymnasium", "stable_baselines3")


def learning_env(market: Market, learn: np.ndarray) -> gymnasium.Env:
    """The market as the environment that Stable-Baselines3 learns in."""
    import gymnasium
    from gymnasium.spaces import Box

    # Only starts whose whole episode lies among the days to learn from.
    starts = learn[learn + (EPISODE - 1) * market.every <= learn[-1]] if len(learn) else learn
    if not len(starts):
        raise ProgramError(f"The bot needs {EPISODE} decisions to learn from; use longer history.")
    places = len(market.cash)
    width = len(market.seen(int(starts[0]), market.cash))

    class LearningEnv(gymnasium.Env):
        action_space = Box(-1.0, 1.0, (places,), np.float32)
        observation_space = Box(-np.inf, np.inf, (width,), np.float32)

        def reset(
            self, *, seed: int | None = None, options: dict | None = None
        ) -> tuple[np.ndarray, dict]:
            super().reset(seed=seed, options=options)
            self.t, self.made = int(self.np_random.choice(starts)), 0
            self.held = market.cash
            return _observed(market, self.t, market.cash), {}

        def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
            wanted = market.weights(action)
            growth, self.held, _ = market.step(self.t, self.held, wanted)
            shown = market.at_next_close(self.t, wanted)
            self.t, self.made = self.t + market.every, self.made + 1
            # The market does not end after a year, only the episode does: cut short, not over.
            cut = self.made == EPISODE
            return _observed(market, self.t, shown), float(np.log(growth)), False, cut, {}

    return LearningEnv()


def _observed(market: Market, t: int, weights: np.ndarray) -> np.ndarray:
    return market.seen(t, weights).astype(np.float32)


def run_seed(market: Market, request: dict, seed: int) -> np.ndarray:
    """One bot: it learns, then walks once over the days to read; its weights a decision."""
    from stable_baselines3 import PPO

    env = learning_env(market, request["learn"])
    bot = PPO("MlpPolicy", env, seed=seed, device="cpu", verbose=0)
    bot.learn(int(request.get("steps", STEPS)))

    def choose(t: int, held: np.ndarray) -> np.ndarray:
        return market.weights(bot.predict(_observed(market, t, held), deterministic=True)[0])

    return market.walk(request["read"], choose)[2]


def main(request: dict) -> dict:
    began = time.monotonic()
    seeds = [int(seed) for seed in request.get("seeds", SEEDS)]
    for package in NEEDS:
        if importlib.util.find_spec(package) is None:
            why = f"the lab does not hold the package {package}"
            return {"runs": [{"seed": seed, "missing": why} for seed in seeds]}
    import torch

    torch.set_num_threads(int(request.get("threads", THREADS)))
    try:
        market = Market(
            request["opened"], request["close"], float(request["cost"]), int(request["every"])
        )
    except ValueError as error:
        raise ProgramError(str(error)) from None
    runs, longest = [], 0.0
    for seed in seeds:
        used = time.monotonic() - began
        if used + longest > float(request["seconds"]):
            runs.append({"seed": seed, "missing": "the time was used up"})
            continue
        runs.append({"seed": seed, "weights": run_seed(market, request, seed)})
        longest = max(longest, time.monotonic() - began - used)
    return {"runs": runs}


if __name__ == "__main__":
    serve(main)
