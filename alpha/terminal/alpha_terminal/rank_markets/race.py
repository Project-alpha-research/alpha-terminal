"""Does a model beat plain momentum? Several models and momentum, read on the same days and markets.

Why it is built this way: a trained model is worth its trouble only when it adds to a rank that
learns nothing. The models run in the lab (`workers/lab/rank_models.py`) on the days, the features
and the gaps of `rank_markets`. Momentum needs no lab and is worked out here. A model that has no
score where another has one would be read on other days, so only what every line can score is read.
The answer is the daily difference to momentum: both lines share most of their good and bad days,
so their own two ranges overlap even when one is steadily ahead.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from alpha_terminal.engine.walkforward import sharpe
from alpha_terminal.home.momentum import momentum
from alpha_terminal.lab import LabError, run_lab
from alpha_terminal.rank_markets.ledger import record_call
from alpha_terminal.rank_markets.race_report import MODEL_NAMES, MOMENTUM, render_race
from alpha_terminal.rank_markets.reading import (
    MIN_MARKETS,
    Series,
    figures,
    forward_returns,
    read_scores,
)
from alpha_terminal.research.reading import ResearchError
from alpha_terminal.text import Reading

MOST_MODELS = 4
# A later model can take longer than the longest before it, and a call that is stopped gives
# nothing at all, so the lab starts no model that could end in the last part of the time.
SPARE_SECONDS = 120


def race_names(models: Sequence[str] | str) -> list[str]:
    """The lines to show, momentum first, then the models in the order asked, each once."""
    asked = [models] if isinstance(models, str) else list(models)
    for name in asked:
        if name not in MODEL_NAMES:
            raise ResearchError(
                f"There is no model named {name!r}. The known ones: {', '.join(MODEL_NAMES)}."
            )
    names = list(dict.fromkeys([MOMENTUM, *asked]))
    if len(names) > 1 + MOST_MODELS:
        raise ResearchError(
            f"At most {MOST_MODELS} models besides momentum fit in one call, not {len(names) - 1}."
        )
    return names


def momentum_scores(close: pd.DataFrame) -> np.ndarray:
    """(days, markets): the close 21 bars ago over the close 252 bars ago, less 1.

    Counted on each market's own bars, so a day on which it did not trade moves nothing.
    """
    own = {name: momentum(prices.dropna()) for name, prices in close.items()}
    wide = pd.DataFrame(own).reindex(index=close.index, columns=close.columns)
    return wide.to_numpy(float, copy=True)


def handed_on(scores: np.ndarray, seed: int) -> np.ndarray:
    """Each market gets the scores of the next market on one random ring, every day the same one.

    As the lab hands on outcomes to the models' twins; a market without a score is passed over.
    """
    ring = np.random.default_rng(seed).permutation(scores.shape[1])
    out = scores.copy()
    for row in out:
        held = ring[np.isfinite(row[ring])]
        row[held] = row[np.roll(held, -1)]
    return out


def _ask_lab(names: list[str], question: dict, seconds: float) -> list[dict]:
    if not names:
        return []
    payload = question | {"deals": 1, "models": names, "seconds": max(seconds - SPARE_SECONDS, 0)}
    return run_lab("rank_models", payload, seconds)["models"]


def _momentum_line(close: pd.DataFrame, first: int, seed: int) -> dict:
    scores = momentum_scores(close)
    scores[:first] = np.nan  # the models are not read before this day either
    return {"scores": scores, "shuffled": handed_on(scores, seed)[None]}


def _read_alike(lines: dict[str, dict], opened: pd.DataFrame, data: dict) -> dict:
    """Every line read by `read_scores` where all of them have scores."""
    horizon, prices = data["horizon"], opened.to_numpy(dtype=np.float64)
    outcome = np.isfinite(forward_returns(prices, horizon))
    known = {name: np.isfinite(one["scores"]) & outcome for name, one in lines.items()}
    shared = np.logical_and.reduce(list(known.values()))
    readable = [cells.sum(axis=1) >= MIN_MARKETS for cells in known.values()]

    def read(scores: np.ndarray) -> tuple[pd.DatetimeIndex, dict[str, Series]]:
        rate, same = data["commission_pct"] / 100, np.where(shared, scores, np.nan)
        return read_scores(same, prices, opened.index, horizon, rate, data["seed"])

    series, shown = {}, {}
    for name, one in lines.items():
        days, series[name] = read(one["scores"])
        if not len(days):
            raise ResearchError(
                "No day of these bars has an outcome that every line can be read on."
            )
        twin = read(one["shuffled"][0])[1]
        found = {k: series[name][k] for k in ("rank_corr", "top_less_all")}
        shown[name] = figures(found, horizon) | {
            "shuffled": twin["rank_corr"].mean(),
            "families": one.get("families"),
        }
    base = series[MOMENTUM]["rank_corr"]
    less = {
        name: Series(one["rank_corr"].values - base.values, base.recent)
        for name, one in series.items()
        if name != MOMENTUM
    }
    return {
        "read_from": int(days[0].timestamp()),
        "read_to": int(days[-1].timestamp()),
        "read_days": len(days),
        "left_out_days": int(np.logical_or.reduce(readable).sum()) - len(days),
        "lines": shown,
        "differences": figures(less, horizon),
        "sharpes": [sharpe(one["top_less_all"].values) for one in series.values()],
    }


def race(
    names: list[str], frames: dict[str, pd.DataFrame], question: dict, data: dict, seconds: float
) -> Reading:
    """The lines of `names` beside each other; `data` holds the facts of the call so far."""
    close, asked = frames["close"], sorted(names)
    try:
        answers = _ask_lab([n for n in names if n != MOMENTUM], question, seconds)
    except LabError as error:
        record_call(close, data, error, more_options={"models": asked, "ran": []})
        raise
    lines = {MOMENTUM: _momentum_line(close, question["folds"][0]["read"][0], data["seed"])}
    lines |= {one["name"]: one for one in answers if "missing" not in one}
    data |= {
        "models": names,
        "missing": {one["name"]: one["missing"] for one in answers if "missing" in one},
    }
    data |= _read_alike(lines, frames["open"], data)
    # What ran is part of the look: asked again when the lab holds more, the list tries more.
    data["recorded"] = record_call(
        close,
        data,
        variants=len(lines),
        sharpes=data["sharpes"],
        more_options={"models": asked, "ran": sorted(lines)},
    )
    return Reading(render_race(data), data)
