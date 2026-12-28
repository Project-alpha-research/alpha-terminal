"""Lab program: how unlike its own past each market's last bars are.

One start serves every market, because STUMPY spends about 7 seconds compiling itself at each start
and then a few hundredths of a second on a market. A market that cannot be scored comes back with
its reason and does not stop the others.

STUMPY's own setting lets the closest earlier stretch share three quarters of its bars with the last
one, and then a wild month looks usual because it resembles itself five days ago (measured on a
planted zigzag: percentile 49 with it, 100 without). So the setting is changed to no shared bars, as
in the lookalike reading; the carried `novelty_score` reads it and stays as it is.
"""

from __future__ import annotations

import numpy as np
import stumpy
from lab_io import serve

from alpha_core import DataError
from alpha_patterns.lookalike import novelty_score
from alpha_patterns.series import OHLCV

stumpy.config.STUMPY_EXCL_ZONE_DENOM = 1  # a neighbour starts more than one whole window earlier
WARMUP = 5  # windows; the carried default, named here because the reason below counts with it


def _score(window: int, ts: np.ndarray, close: np.ndarray) -> dict:
    needed = (WARMUP + 1) * window + 1
    if len(close) < needed:
        return {"reason": f"has {len(close)} daily bars and needs {needed}"}
    if np.ptp(close[-window:]) <= 1e-9 * abs(close[-1]):
        return {"reason": f"its last {window} closes are all the same"}
    flat = np.zeros(len(close))
    try:
        # The score reads closes only, so an odd high or low in the data cannot stop it.
        bars = OHLCV(ts, close, close, close, close, flat)
        found = novelty_score(bars, window, as_of=float(ts[-1]), warmup=WARMUP * window)
    except DataError:
        return {"reason": "its bars hold a price or a date that cannot be used"}
    return {
        "score": found.score,
        "likeness": found.correlation,
        "percentile": found.percentile,
        "earlier": found.earlier_scores,
    }


def main(payload: dict) -> dict:
    window = payload["window"]
    return {
        symbol: _score(window, bars["ts"], bars["close"])
        for symbol, bars in payload["markets"].items()
    }


if __name__ == "__main__":
    serve(main)
