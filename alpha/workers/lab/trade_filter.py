"""Lab program: a forest learns which trades gained, and says so for later trades it has not seen.

It is started by `alpha_terminal.lab.run_lab("trade_filter", ...)`. The caller makes the table and
the folds; each fold learns from trades that had ended before the ones it reads. A trade is kept
when its chance is above the middle chance of the trades learned from, each judged only by trees
that did not see it (out of bag). So about half are kept and no level is tuned. The same is done
with the outcomes dealt out at random: that is what a filter shows when there is nothing to learn.

Payload: `x` (trades, features), `gained` (0 or 1), `weight`, `folds` (list of [learn, read]),
`deals`, `seed`, `threads`. Answer: `chance` and `kept` (trades; nan where never read),
`kept_dealt` (deals, trades), `use` (features): the area under the curve lost on the read trades
when that column is mixed. Mixed 5 times, averaged over the folds by their trades.
"""

from __future__ import annotations

import numpy as np
from lab_io import ProgramError, serve
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

TREES, MIXES = 200, 5


def _forest(x: np.ndarray, y: np.ndarray, w: np.ndarray, seed: int, threads: int):
    # Every tree draws about as many trades as are independent (book, section 4.5).
    share = float(np.clip(w.mean(), 0.1, 1.0))
    model = RandomForestClassifier(
        TREES, max_features="sqrt", min_samples_leaf=max(5, len(x) // 50), max_samples=share,
        oob_score=True, random_state=seed, n_jobs=threads,
    ).fit(x, y, sample_weight=w)  # fmt: skip
    model.n_jobs = 1  # threads add the trees in any order, and the last digit then changes
    return model


def main(request: dict) -> dict:
    x, gained, weight = (np.asarray(request[k]) for k in ("x", "gained", "weight"))
    seed, threads, deals = (int(request[k]) for k in ("seed", "threads", "deals"))
    rng = np.random.default_rng(seed)
    chance = np.full(len(x), np.nan)
    kept = np.full((deals + 1, len(x)), np.nan)
    use, counted = np.zeros(x.shape[1]), 0
    for learn, read in ((np.asarray(a), np.asarray(b)) for a, b in request["folds"]):
        for deal in range(deals + 1):
            y = gained[learn] if deal == 0 else rng.permutation(gained[learn])
            if len(np.unique(y)) < 2:
                raise ProgramError("All the earlier trades ended the same way: nothing to learn.")
            model = _forest(x[learn], y, weight[learn], seed + deal, threads)
            found = model.predict_proba(x[read])[:, 1]
            kept[deal, read] = found > np.nanmedian(model.oob_decision_function_[:, 1])
            if deal == 0:
                chance[read] = found
                if len(np.unique(gained[read])) == 2:
                    lost = permutation_importance(
                        model, x[read], gained[read],
                        scoring="roc_auc", n_repeats=MIXES, random_state=seed,
                    )  # fmt: skip
                    use += len(read) * lost.importances_mean
                    counted += len(read)
    return {
        "chance": chance,
        "kept": kept[0],
        "kept_dealt": kept[1:],
        "use": use / counted if counted else np.full(x.shape[1], np.nan),
    }


if __name__ == "__main__":
    serve(main)
