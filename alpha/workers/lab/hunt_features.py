"""Lab program: published formulas on many markets, for the edge hunt: Qlib's 158 and Alpha101.

It is started by `alpha_terminal.lab.run_lab("hunt_features", ...)`. It writes no formula: names and
texts come from Qlib's own `Alpha158` handler and Qlib's operators do the sums (`alpha158.py`). The
101 formulas of 2015, those of them that need no industry, are the copied file of FactorBench
(`vendor/SOURCE.md`); they rank all markets of a day, so they are worked out on the whole table.

Two questions. Without `bars` it answers `names`, all of them, and `prices`, those that rank by the
price or the number of shares itself. They are found on made-up markets, by giving each market the
prices and volumes that it would have after a split of its own: an order of the markets that moves
then knows later splits. With `bars` (open, high, low, close and volume, each as days by markets)
and `numbers`, the places of the formulas in that list, it answers `blocks`: arrays of float32, days
by markets by formulas, at most `BLOCK` formulas each. So no array of all formulas is ever made, and
500 markets stay far under 2 GB.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from alpha158 import BAR_FIELDS, alpha158, alpha158_config
from lab_io import ProgramError, serve
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor"))

from methods.alpha101.alpha101 import Alpha101

BLOCK, QLIB = 32, 158
_DAYS, _MARKETS, _WARM = 420, 24, 270  # the longest formula looks 250 days back
_MOVED = 0.02  # of the places of the markets; ties in the last digit move a few


def names_of_both() -> list[str]:
    return [*alpha158_config()[1], *Alpha101.alpha_names(Alpha101)]


def _split(bars: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The same markets, each after a split of its own."""
    parts = np.exp(np.random.default_rng(1).normal(0, 1, bars["close"].shape[1]))
    return {
        name: values / parts if name == "volume" else values * parts
        for name, values in bars.items()
    }


def _made_up() -> dict[str, np.ndarray]:
    rng, shape = np.random.default_rng(0), (_DAYS, _MARKETS)
    level = rng.normal(0, 0.8, _MARKETS)
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, shape), axis=0) + level)
    open_ = close * np.exp(rng.normal(0, 0.005, shape))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.004, shape)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.004, shape)))
    volume = np.exp(rng.normal(13, 1, _MARKETS) + rng.normal(0, 0.3, shape))
    return {"open": open_, "high": high, "low": low, "close": close, "volume": volume}


def prices_among(names: list[str]) -> list[str]:
    """The formulas whose order of the markets moves when the markets were split."""
    bars, every = _made_up(), list(range(len(names)))
    found = []
    for once, split in zip(tables(bars, every), tables(_split(bars), every), strict=True):
        places = [rankdata(block[_WARM:], axis=1, nan_policy="omit") for block in (once, split)]
        moved = np.nanmean(np.abs(places[0] - places[1]) > 0.6, axis=(0, 1))
        found += [bool(share > _MOVED) for share in moved]
    return [name for name, one in zip(names, found, strict=True) if one]


def _of_2015(bars: dict[str, np.ndarray], wanted: list[str]) -> dict[str, np.ndarray]:
    if not wanted:
        return {}
    made = Alpha101(*(pd.DataFrame(bars[name]) for name in BAR_FIELDS))
    there = np.isfinite(bars["close"])
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        # A day without a bar has no value; the copied file gives it one.
        return {
            name: np.where(there, getattr(made, name)().to_numpy(dtype=float), np.nan)
            for name in wanted
        }


def tables(bars: dict[str, np.ndarray], numbers: list[int]) -> list[np.ndarray]:
    names = names_of_both()
    days, markets = bars["close"].shape
    parts = [numbers[at : at + BLOCK] for at in range(0, len(numbers), BLOCK)]
    blocks = [np.empty((days, markets, len(part)), dtype=np.float32) for part in parts]
    if any(number < QLIB for number in numbers):
        for market in range(markets):
            found = alpha158({name: bars[name][:, market] for name in BAR_FIELDS})
            for block, part in zip(blocks, parts, strict=True):
                ours = [at for at, number in enumerate(part) if number < QLIB]
                block[:, market, ours] = found[:, [part[at] for at in ours]]
    for block, part in zip(blocks, parts, strict=True):
        late = {at: names[number] for at, number in enumerate(part) if number >= QLIB}
        made = _of_2015(bars, list(late.values()))
        for at, name in late.items():
            with np.errstate(over="ignore"):  # too large for this form: infinite, and no value
                block[:, :, at] = made[name]
    return blocks


def main(request: dict) -> dict:
    names = names_of_both()
    if "bars" not in request:
        return {"names": names, "prices": prices_among(names)}
    numbers = [int(number) for number in request["numbers"]]
    if not numbers or not set(numbers) <= set(range(len(names))):
        raise ProgramError(f"A formula has a number from 0 to {len(names) - 1}.")
    return {"blocks": tables(request["bars"], numbers)}


if __name__ == "__main__":
    serve(main)
