"""Lab program: several models on the same days, features and gaps, scored on days none has seen.

It is started by `alpha_terminal.lab.run_lab("rank_models", ...)`. The features, the labels, the
shuffled labels and the days are those of `rank_markets.py`; only the model changes, so a difference
between two rows of the answer is a difference between two models. The caller turns the scores into
readings.

What a model uses is measured on the unseen days: one family of features at a time is mixed among
the markets of the same day, and the loss of rank correlation is what the model had from it. A
tree's own importance is measured on the days it learned, so it praises noise too.

Payload: that of `rank_markets.py` with `models` (names from FITS) and `seconds`. Answer: `models`,
one entry a name in the order asked, with `scores` (days, markets), `shuffled` (deals, days,
markets) and `families` (name to loss), or with `missing`, why it was not run.
"""

from __future__ import annotations

import importlib.util
import time
from collections.abc import Callable

import numpy as np
from alpha158 import BAR_FIELDS, alpha158, alpha158_config
from lab_io import serve
from rank_labels import handed_on, labels, rings
from rank_markets import MODEL, PATIENCE, ROUNDS, _table

PLAIN_ROWS = 100_000
RIDGE_SHARE = 0.001
Scorer = Callable[[np.ndarray], np.ndarray]
# The families of Alpha158 by the start of a feature's name, the longest start first.
FAMILIES = {
    "volume": ("VSUM", "VSTD", "VMA", "WVMA", "CORR", "CORD"),
    "today's bar": ("KMID", "KLEN", "KUP", "KLOW", "KSFT", "OPEN0", "HIGH0", "LOW0", "VWAP0"),
    "place in the range": ("MAX", "MIN", "QTL", "RANK", "RSV", "IMAX", "IMIN", "IMXD"),
    "size of the swings": ("STD", "RSQR", "RESI"),
    "direction": ("ROC", "MA", "BETA", "CNT", "SUM"),
}


def family_columns() -> dict[str, list[int]]:
    """Which columns each family holds; every feature belongs to exactly one."""
    found: dict[str, list[int]] = {name: [] for name in FAMILIES}
    for column, feature in enumerate(alpha158_config()[1]):
        # "IMAX5" starts with no other family's word, "MAX5" is no "MA": the longest start wins.
        fits = [
            (len(start), name)
            for name, starts in FAMILIES.items()
            for start in starts
            if feature.startswith(start)
        ]
        found[max(fits)[1]].append(column)
    return found


class _Plain:
    """Fills holes with the training median and brings each column to spread 1, for the models
    that cannot read a hole. Both come from training rows alone, thinned evenly to save memory."""

    def __init__(self, x: np.ndarray) -> None:
        some = x[:: 1 + len(x) // PLAIN_ROWS]
        self.middle = np.nan_to_num(np.nanmedian(some, axis=0))
        spread = np.nanstd(some, axis=0)
        self.spread = np.where(np.isfinite(spread) & (spread > 0), spread, 1.0).astype(np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        out = x.astype(np.float32)  # always a copy; the rest is done in it
        out -= self.middle
        out /= self.spread
        out[~np.isfinite(out)] = 0.0
        return np.clip(out, -5, 5, out=out)


def fit_linear(x: tuple, y: tuple, seed: int, threads: int) -> Scorer:
    from sklearn.linear_model import Ridge

    plain = _Plain(x[0])
    rows, after = plain(x[0]), y[0].astype(np.float32)
    # Many of the features are nearly copies of each other, so the usual solver fails in 32 bits
    # and falls back to a full decomposition (7 GB on the library); lsqr needs one more copy of the
    # table. The mean outcome is left out: it is the same for every market, so it moves no rank.
    penalty = RIDGE_SHARE * len(rows)
    model = Ridge(alpha=penalty, fit_intercept=False, solver="lsqr", copy_X=False)
    model.fit(rows, after - after.mean())
    return lambda some: model.predict(plain(some))


def fit_lightgbm(x: tuple, y: tuple, seed: int, threads: int) -> Scorer:
    import lightgbm as lgb

    params = {**MODEL, "num_threads": threads, "seed": seed, "deterministic": True}
    params |= {"force_row_wise": True, "verbosity": -1}
    train = lgb.Dataset(x[0], y[0], params=params)
    valid = lgb.Dataset(x[1], y[1], reference=train, params=params)
    stop = lgb.early_stopping(PATIENCE, verbose=False)
    model = lgb.train(params, train, ROUNDS, valid_sets=[valid], callbacks=[stop])
    return lambda rows: model.predict(rows, num_iteration=model.best_iteration)


def fit_xgboost(x: tuple, y: tuple, seed: int, threads: int) -> Scorer:
    from xgboost import XGBRegressor

    model = XGBRegressor(
        n_estimators=647, learning_rate=0.0421, max_depth=8, subsample=0.8789,
        colsample_bytree=0.8879, tree_method="hist", early_stopping_rounds=PATIENCE,
        random_state=seed, n_jobs=threads,
    )  # fmt: skip
    model.fit(x[0], y[0], eval_set=[(x[1], y[1])], verbose=False)
    return model.predict  # it uses the best round by itself


def fit_catboost(x: tuple, y: tuple, seed: int, threads: int) -> Scorer:
    from catboost import CatBoostRegressor

    model = CatBoostRegressor(
        iterations=ROUNDS, learning_rate=0.0421, depth=6, subsample=0.8789,
        bootstrap_type="Bernoulli", random_seed=seed, thread_count=threads,
        allow_writing_files=False, verbose=False,
    )  # fmt: skip
    model.fit(x[0], y[0], eval_set=(x[1], y[1]), early_stopping_rounds=PATIENCE)
    return model.predict


def fit_neural(x: tuple, y: tuple, seed: int, threads: int) -> Scorer:
    from sklearn.neural_network import MLPRegressor

    plain = _Plain(x[0])
    model = MLPRegressor(
        hidden_layer_sizes=(64, 32), batch_size=4096, max_iter=10, random_state=seed
    )
    model.fit(plain(x[0]), y[0])
    return lambda rows: model.predict(plain(rows))


FITS: dict[str, tuple[Callable, str]] = {
    "linear": (fit_linear, "sklearn"),
    "lightgbm": (fit_lightgbm, "lightgbm"),
    "xgboost": (fit_xgboost, "xgboost"),
    "catboost": (fit_catboost, "catboost"),
    "neural": (fit_neural, "sklearn"),
}


def _ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values))
    ranks[order] = np.arange(len(values))
    return ranks


def rank_corr(scores: np.ndarray, outcome: np.ndarray) -> float:
    """The mean rank correlation a day; a day with one score for all counts as 0."""
    found = []
    for one, after in zip(scores, outcome, strict=True):
        both = np.isfinite(one) & np.isfinite(after)
        if both.sum() < 3:
            continue
        flat = np.ptp(one[both]) == 0
        found.append(0.0 if flat else np.corrcoef(_ranks(one[both]), _ranks(after[both]))[0, 1])
    return float(np.mean(found)) if found else float("nan")


def _scored(score: Scorer, block: np.ndarray) -> np.ndarray:
    """(days, markets) scores of a (markets, days, features) block; NaN where there is no bar."""
    markets, days, width = block.shape
    rows = block.reshape(-1, width)
    known = np.isfinite(rows).any(axis=1)
    out = np.full(len(rows), np.nan)
    if known.any():
        out[known] = score(rows[known])
    return out.reshape(markets, days).T


def _mixed(block: np.ndarray, columns: list[int], rng: np.random.Generator) -> np.ndarray:
    """The block with one family's columns taken from another market of the same day."""
    out = block.copy()
    here = np.isfinite(block).any(axis=2)
    for day in range(block.shape[1]):
        held = np.flatnonzero(here[:, day])
        given = rng.permutation(held)
        out[np.ix_(held, [day], columns)] = block[np.ix_(given, [day], columns)]
    return out


def run_model(name: str, features: np.ndarray, sets: list[np.ndarray], request: dict) -> dict:
    fit, seed, threads = FITS[name][0], int(request["seed"]), int(request["threads"])
    days, markets = sets[0].shape
    scores = np.full((len(sets), days, markets), np.nan)
    families = family_columns()
    lost: dict[str, list[float]] = {family: [] for family in families}
    weight = []
    rng = np.random.default_rng(seed)
    # The newest year has the largest table and goes first: macOS keeps freed blocks and fills them
    # again only when the next one is not larger (7 GB in the other order, 3 GB in this one).
    for fold in reversed(request["folds"]):
        x, at = zip(
            *(_table(features, sets[0], fold[part]) for part in ("train", "valid")), strict=True
        )
        first, end = fold["read"]
        block = features[:, first:end]
        for number, label in enumerate(sets):
            score = fit(x, tuple(label[where] for where in at), seed, threads)
            scores[number, first:end] = _scored(score, block)
            if number:
                continue
            whole = rank_corr(scores[0, first:end], label[first:end])
            weight.append(end - first)
            for family, columns in families.items():
                mixed = _scored(score, _mixed(block, columns, rng))
                lost[family].append(whole - rank_corr(mixed, label[first:end]))
    known = np.isfinite(np.array(next(iter(lost.values()))))
    share = np.array(weight)[known]
    return {
        "name": name,
        "scores": scores[0],
        "shuffled": scores[1:],
        "families": {
            family: float(np.average(np.array(values)[known], weights=share))
            for family, values in lost.items()
        },
    }


def main(request: dict) -> dict:
    began = time.monotonic()
    bars = request["bars"]
    days, markets = bars["close"].shape
    seed = int(request["seed"])
    features = np.empty((markets, days, len(alpha158_config()[1])), dtype=np.float32)
    for m in range(markets):
        features[m] = alpha158({name: bars[name][:, m] for name in BAR_FIELDS})
    real = labels(bars["open"], int(request["horizon"]))
    real[~np.isfinite(bars["close"])] = np.nan
    circles = rings(markets, int(request["deals"]), np.random.default_rng(seed))
    sets = [real, *(handed_on(real, circle) for circle in circles)]
    answers, longest = [], 0.0
    for name in request["models"]:
        needs = FITS[name][1]
        used = time.monotonic() - began
        if importlib.util.find_spec(needs) is None:
            answers.append({"name": name, "missing": f"the lab does not hold the package {needs}"})
        elif used + longest > float(request["seconds"]):
            answers.append({"name": name, "missing": "the time was used up"})
        else:
            answers.append(run_model(name, features, sets, request))
            longest = max(longest, time.monotonic() - began - used)
    return {"models": answers}


if __name__ == "__main__":
    serve(main)
