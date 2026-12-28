"""Lab program: score every market on days the model has not seen, with LightGBM on Alpha158.

It is started by `alpha_terminal.lab.run_lab("rank_markets", ...)`, so the terminal never imports
Qlib or LightGBM. It only trains and scores: which days train and which are read is decided by the
caller (`alpha_terminal.rank_markets.folds`), and the caller also turns the scores into readings,
because that maths is tested there without this environment.

Why it is built this way: the label is the return from the next open to the open `horizon` days
later, ranked against the other markets of the same day (Qlib's own z-score by day), so the model
learns which market does better and not which year was good. Every split also fits `deals` models on
the same bars with each market's labels handed to another market (`rank_labels.handed_on`). Those
models can know nothing, so what they score is what this method shows when there is nothing to find.

Payload: `bars` with open, high, low, close and volume as (days, markets), `horizon`, `seed`,
`threads`, `deals`, `folds` as a list of {"train", "valid", "read"} and `today`, one more of them,
each span as [first, last + 1] in rows. Answer: `scores` in the shape of the bars, NaN on each day
no split reads, `shuffled` as (deals, days, markets), `today`, one score a market for the last day,
and `fits`.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
from alpha158 import BAR_FIELDS, alpha158, alpha158_config
from lab_io import serve
from rank_labels import handed_on, labels, rings

# Qlib's published LightGBM settings for Alpha158 on 300 stocks
# (examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml), taken as they are: a
# setting tuned on our own bars would make the unseen years seen.
MODEL = {
    "objective": "mse",
    "colsample_bytree": 0.8879,
    "learning_rate": 0.2,
    "subsample": 0.8789,
    "lambda_l1": 205.6999,
    "lambda_l2": 580.9768,
    "max_depth": 8,
    "num_leaves": 210,
}
ROUNDS, PATIENCE = 1000, 50  # the defaults of Qlib's LGBModel


def _table(features: np.ndarray, label: np.ndarray, span: list[int]) -> tuple:
    """The usable rows of a span: (rows, 158) features, and where they sit."""
    days, markets = np.nonzero(np.isfinite(label[span[0] : span[1]]))
    return features[markets, days + span[0]], (days + span[0], markets)


def _fit(train: lgb.Dataset, valid: lgb.Dataset, params: dict) -> lgb.Booster:
    stop = lgb.early_stopping(PATIENCE, verbose=False)
    return lgb.train(params, train, ROUNDS, valid_sets=[valid], callbacks=[stop])


def run_fold(
    features: np.ndarray, sets: list[np.ndarray], fold: dict, params: dict
) -> tuple[np.ndarray, dict]:
    """Fit on `train`, stop on `valid`, score `read`, once for each set of labels in `sets`.

    The sets hold the same days and markets, so the first one says which rows are used.
    """
    x_train, at_train = _table(features, sets[0], fold["train"])
    x_valid, at_valid = _table(features, sets[0], fold["valid"])
    keep = {**params, "free_raw_data": False}
    train = lgb.Dataset(x_train, sets[0][at_train], params=keep).construct()
    del x_train
    valid = lgb.Dataset(x_valid, sets[0][at_valid], reference=train, params=keep).construct()
    first, end = fold["read"]
    block = features[:, first:end].reshape(-1, features.shape[2])
    known = np.isfinite(block).any(axis=1)
    scores, rounds = np.full((len(sets), end - first, len(features)), np.nan), []
    for number, label in enumerate(sets):
        # The bins of the features do not depend on the labels, so one table serves every model.
        train.set_label(label[at_train])
        valid.set_label(label[at_valid])
        model = _fit(train, valid, params)
        scored = np.full(len(block), np.nan)
        scored[known] = model.predict(block[known], num_iteration=model.best_iteration)
        scores[number] = scored.reshape(len(features), end - first).T
        rounds.append(model.best_iteration)
    return scores, {"rows": len(at_train[0]), "rounds": rounds}


def main(request: dict) -> dict:
    bars = request["bars"]
    days, markets = bars["close"].shape
    seed = int(request["seed"])
    params = {
        **MODEL,
        "num_threads": int(request["threads"]),
        "seed": seed,
        "deterministic": True,
        "force_row_wise": True,
        "verbosity": -1,
    }
    features = np.empty((markets, days, len(alpha158_config()[1])), dtype=np.float32)
    for m in range(markets):
        features[m] = alpha158({name: bars[name][:, m] for name in BAR_FIELDS})
    real = labels(bars["open"], int(request["horizon"]))
    real[~np.isfinite(bars["close"])] = np.nan
    circles = rings(markets, int(request["deals"]), np.random.default_rng(seed))
    sets = [real, *(handed_on(real, circle) for circle in circles)]
    scores = np.full((len(sets), days, markets), np.nan)
    fits = []
    for fold in request["folds"]:
        scores[:, slice(*fold["read"])], fit = run_fold(features, sets, fold, params)
        fits.append(fit)
    # Today's list comes from one more fit, on every day whose outcome is known by now.
    today, fit = run_fold(features, sets[:1], request["today"], params)
    fits.append(fit)
    return {"scores": scores[0], "shuffled": scores[1:], "today": today[0, -1], "fits": fits}


if __name__ == "__main__":
    serve(main)
