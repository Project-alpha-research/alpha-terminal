"""The few checks that ask of a test where its return comes from.

Plain functions over the per-bar returns and the trades that `run_store` keeps. Every answer carries
the Sharpe range; the rest (the track record needed, trade streaks, profit concentration and
break-even cost) are computed by the report from the stored result of the newest run, so no answer
carries them and a run costs no extra time. The statistics come from the carried
`alpha_validation` where it has them; it has no minimum track record length, so that is written
here from the paper (Bailey and López de Prado) in a few lines.

These are readings. None of them stops anything or says that an idea works.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import NormalDist

import numpy as np
from scipy import stats

from alpha_core import DataError
from alpha_validation.bootstrap import block_bootstrap_ci
from alpha_validation.trade_dependence import trade_runs_test

CHECK_SEED = 20261208
CONFIDENCE = 0.95
RESAMPLES = 1000
# The BCa jackknife costs time that grows with the square of the length, and the resample index
# matrix grows with it: 30,000 bars took 3.7 s, and 100,000 would take about 40 s and 800 MB.
SHARPE_INTERVAL_MAX_BARS = 20_000


def _series(r: np.ndarray) -> np.ndarray:
    x = np.asarray(r, dtype=np.float64)
    if x.ndim != 1 or x.size < 3:
        raise DataError(f"at least 3 returns are needed, got {x.size}")
    if not np.all(np.isfinite(x)):
        raise DataError("the returns hold a value that is not a number")
    return x


def _varies(x: np.ndarray) -> bool:
    # Equal values can still leave a rounding-sized deviation, so look at the values themselves.
    return bool(np.ptp(x) > 0 and np.std(x, ddof=1) > 0)


def moments(r: np.ndarray) -> tuple[float, float, float]:
    """The per-bar Sharpe, the skew and the kurtosis (not excess) of the returns."""
    x = _series(r)
    if not _varies(x):
        raise DataError("the returns do not vary, so they have no Sharpe")
    sharpe = float(np.mean(x) / np.std(x, ddof=1))
    skew = float(stats.skew(x, bias=True))
    kurtosis = float(stats.kurtosis(x, fisher=False, bias=True))
    return sharpe, skew, kurtosis


def _positive(bars_per_year: float) -> None:
    if not bars_per_year > 0:
        raise DataError("the bars in a year must be above 0")


def sharpe_kit(r: np.ndarray, bars_per_year: float, confidence: float = CONFIDENCE) -> dict:
    """The standard error of the yearly Sharpe and the track record needed (Bailey and López de
    Prado): the bars after which the Sharpe measured is above 0 with `confidence`, if it held.
    """
    _positive(bars_per_year)
    sr, g3, g4 = moments(r)
    v = 1 - g3 * sr + (g4 - 1) / 4 * sr**2
    if not v > 0:
        return {"se_annual": None, "min_bars": None, "min_years": None}
    se_annual = math.sqrt(v / (len(r) - 1)) * math.sqrt(bars_per_year)
    if not sr > 0:
        return {"se_annual": se_annual, "min_bars": None, "min_years": None}
    z = NormalDist().inv_cdf(confidence)
    min_bars = math.ceil(1 + v * (z / sr) ** 2)
    return {"se_annual": se_annual, "min_bars": min_bars, "min_years": min_bars / bars_per_year}


def sharpe_interval(
    r: np.ndarray, bars_per_year: float, *, seed: int = CHECK_SEED
) -> tuple[float, float] | None:
    """The 95% block-bootstrap range of the yearly Sharpe; `None` when the returns are too few or
    do not vary. A caller skips it above `SHARPE_INTERVAL_MAX_BARS` returns.
    """
    _positive(bars_per_year)
    x = np.asarray(r, dtype=np.float64)
    if x.ndim != 1 or x.size < 3 or not _varies(x):
        return None
    scale = math.sqrt(bars_per_year)

    def sharpe(values: np.ndarray) -> float:
        spread = float(np.std(values, ddof=1))
        return float(np.mean(values)) / spread * scale if spread > 0 else 0.0

    found = block_bootstrap_ci(
        x,
        sharpe,
        confidence=CONFIDENCE,
        n_resamples=RESAMPLES,
        mean_block=max(1.0, x.size ** (1 / 3)),
        seed=seed,
    )
    if not (math.isfinite(found.lower) and math.isfinite(found.upper)):
        raise DataError("the Sharpe range is not a finite number")
    return found.lower, found.upper


def trade_streaks(pnls: Sequence[float]) -> dict | None:
    """The runs of wins and losses against the number chance would give."""
    found = trade_runs_test(pnls)
    if found is None:
        return None
    return {
        "runs": found.n_runs,
        "expected": found.expected_runs,
        "z": found.z,
        "p": found.p_value,
    }


def concentration(pnls: Sequence[float]) -> dict | None:
    """How much of the trades' summed profit the best tenth of them made."""
    n = len(pnls)
    net = float(sum(pnls))
    if n == 0 or not net > 0:
        return None
    top = -(-n // 10)  # the tenth rounded up, in whole numbers so no float product moves it
    best = sorted(pnls, reverse=True)
    return {
        "trades": n,
        "top": top,
        "top_share": float(sum(best[:top])) / net,
        "without_best": net - best[0],
    }


def break_even_cost(net: float, cost_total: float, cost_pct: float) -> float | None:
    """The cost per side, in percent, at which the profit before costs is used up.

    Costs are taken to scale with the rate: the profit before costs is `net + cost_total`, and
    `cost_total` was paid at `cost_pct`.
    """
    if not (cost_total > 0 and net + cost_total > 0):
        return None
    return cost_pct * (net + cost_total) / cost_total
