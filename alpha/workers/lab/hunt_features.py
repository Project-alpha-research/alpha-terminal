"""Lab program: Qlib's 158 published formulas on many markets, for the edge hunt.

It is started by `alpha_terminal.lab.run_lab("hunt_features", ...)`. It writes no formula: names and
texts come from Qlib's own `Alpha158` handler and Qlib's operators do the sums (`alpha158.py`).

Two questions. Without `bars` it answers `names`, all 158 of them, and `prices`, those whose value
is a price: they are found by doubling every price of a made-up market, because a formula that is
divided by the price does not move then. With `bars` (open, high, low, close and volume, each as
days by markets) and `numbers`, the places of the formulas in that list, it answers `blocks`: arrays
of float32, days by markets by formulas, at most `BLOCK` formulas each. So no array of all formulas
is ever made, and 500 markets stay far under 2 GB.
"""

from __future__ import annotations

import numpy as np
from alpha158 import BAR_FIELDS, alpha158, alpha158_config
from lab_io import ProgramError, serve

BLOCK = 32
_DAYS, _MOVED = 130, 0.01


def prices_among(names: list[str]) -> list[str]:
    """The formulas whose value moves when every price is doubled."""
    rng = np.random.default_rng(0)
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, _DAYS)))
    open_ = close * np.exp(rng.normal(0, 0.005, _DAYS))
    bars = {"open": open_, "close": close, "volume": rng.uniform(1e5, 2e5, _DAYS)}
    bars |= {"high": np.maximum(open_, close) * 1.004, "low": np.minimum(open_, close) * 0.996}
    twice = {name: values * (1 if name == "volume" else 2) for name, values in bars.items()}
    once, doubled = alpha158(bars)[60:], alpha158(twice)[60:]
    apart = np.nanmedian(np.abs(doubled - once), axis=0)
    size = np.nanmedian(np.abs(once), axis=0)
    return [name for name, a, s in zip(names, apart, size, strict=True) if a > _MOVED * s + 1e-6]


def tables(bars: dict[str, np.ndarray], numbers: list[int]) -> list[np.ndarray]:
    days, markets = bars["close"].shape
    parts = [numbers[at : at + BLOCK] for at in range(0, len(numbers), BLOCK)]
    blocks = [np.empty((days, markets, len(part)), dtype=np.float32) for part in parts]
    for market in range(markets):
        found = alpha158({name: bars[name][:, market] for name in BAR_FIELDS})
        for block, part in zip(blocks, parts, strict=True):
            block[:, market] = found[:, part]
    return blocks


def main(request: dict) -> dict:
    names = alpha158_config()[1]
    if "bars" not in request:
        return {"names": names, "prices": prices_among(names)}
    numbers = [int(number) for number in request["numbers"]]
    if not numbers or not set(numbers) <= set(range(len(names))):
        raise ProgramError(f"A formula has a number from 0 to {len(names) - 1}.")
    return {"blocks": tables(request["bars"], numbers)}


if __name__ == "__main__":
    serve(main)
