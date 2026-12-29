"""When does a setup work, and when not? Its matches over slices that were fixed before any result.

The slices are those of `states.py` and one more, the bars since the last match, so nobody can move
an edge until a slice looks good. Each slice stands beside ordinary dates of the same slice: a slice
that is good for every bar does not flatter the setup. Many slices are looked at at once, so each p
value is also corrected for all of them, and the ledger row counts each one as a try. The functions
above `when_it_works` take plain arrays, so another list of dates can be read the same way.

The assistant uses it for a question like "When does this setup work?".
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from alpha_terminal.setup_lab.ahead import cut_counts
from alpha_terminal.setup_lab.controls import CLUSTER_GAP_BARS, RANDOM_DRAWS, TRADES
from alpha_terminal.setup_lab.facts import lookahead_facts
from alpha_terminal.setup_lab.one_horizon import read_one_horizon
from alpha_terminal.setup_lab.report import render_when
from alpha_terminal.setup_lab.states import QUESTIONS, states
from alpha_terminal.setup_lab.study import (
    Rule,
    SetupLabResult,
    look_key,
    record,
    split_parts,
)
from alpha_validation.proportion import benjamini_hochberg

KIND = "when_it_works"
# The eighth question. It needs the matches, so `states` cannot answer it from the bars alone.
SINCE = {"bars since the last match": ("11 to 20", "21 to 60", "over 60 or no match before")}


def bars_since_match(size: int, matches: Sequence[int]) -> np.ndarray:
    """For each of `size` bars, the distance to the last kept match before it, as a label.

    A bar too near to a match has None: it cannot be a match, so it is no ordinary date for one.
    """
    near, middle, far = next(iter(SINCE.values()))
    bars, kept = np.arange(size), np.asarray(matches, dtype=np.int64)
    before = np.searchsorted(kept, bars, side="left")
    # Before the first match the distance has no end.
    distance = bars - np.r_[-np.inf, kept][before]
    labels = np.select(
        [distance <= CLUSTER_GAP_BARS, distance <= 20, distance <= 60], [None, near, middle], far
    )
    return labels.astype(object)


def surprise(own: np.ndarray, ordinary: np.ndarray, rng: np.random.Generator) -> float:
    """How often as many bars drawn from `ordinary` have a mean at least as far from its mean."""
    size, n, centre = len(ordinary), len(own), ordinary.mean()
    draws = np.array(
        [ordinary[rng.choice(size, n, replace=False)].mean() for _ in range(RANDOM_DRAWS)]
    )
    # The same bars added in another order differ in the last digits; that is not a distance.
    reached = np.abs(draws - centre) >= abs(own.mean() - centre) - 1e-12
    return float((1 + reached.sum()) / (1 + RANDOM_DRAWS))


def corrected(ps: Sequence[float]) -> list[float]:
    """Each p value corrected for all of them (Benjamini and Hochberg 1995, JRSS B 57(1))."""
    # The correction refuses an empty list, and a run can have no slice with a trade.
    return benjamini_hochberg(ps).qvalues.tolist() if ps else []


def _questions(labels: Mapping[str, np.ndarray]) -> dict[str, tuple[str, ...]]:
    """The questions that have labels, each with its slices, in the fixed order."""
    return {q: words for q, words in (QUESTIONS | SINCE).items() if q in labels}


def slice_rows(
    ts: np.ndarray,
    matches: np.ndarray,
    usable: tuple[np.ndarray, np.ndarray],
    labels: Mapping[str, np.ndarray],
    rng: np.random.Generator,
) -> list[dict]:
    """One row per slice that holds a match, in the fixed order of the questions in `labels`.

    `matches` are bars with a complete horizon, `usable` the positions and returns of every bar
    that has one, and `labels` one label per bar of the frame for each question.
    """
    positions, returns = usable
    own = returns[matches - positions[0]]
    rows = []
    for question, words in _questions(labels).items():
        at_match, at_bar = labels[question][matches], labels[question][positions]
        for word in words:
            mine = at_match == word
            if not mine.any():
                continue
            ordinary = returns[at_bar == word]
            rows.append(
                {
                    "question": question,
                    "label": word,
                    "n": int(mine.sum()),
                    "mean": float(own[mine].mean()),
                    "ordinary": float(ordinary.mean()),
                    **split_parts(ts, matches[mine], own[mine]),
                    "p": surprise(own[mine], ordinary, rng),
                }
            )
    for row, value in zip(rows, corrected([row["p"] for row in rows]), strict=True):
        row["corrected_p"] = value
    return rows


def when_it_works(
    df: pd.DataFrame,
    rule: Rule,
    *,
    symbol: str,
    warmup: int = 0,
    horizon: int = 5,
    commission_pct: float | None = None,
    seed: int = 7,
) -> SetupLabResult:
    """The mean return after the matches of `rule` in each fixed slice, beside ordinary dates.

    `df`, `rule` and `warmup` are those of `setup_lab`; `horizon` is the number of bars held.
    """
    read = read_one_horizon(
        df,
        rule,
        symbol=symbol,
        warmup=warmup,
        horizon=horizon,
        commission_pct=commission_pct,
        seed=seed,
        purpose="slice",
    )
    if isinstance(read, str):
        # No return was looked at, so there is no try to record.
        return SetupLabResult(text=read, data={"symbol": symbol, "slices": [], "matches": []})
    kept, complete, own = read.facts["match_bars"], read.complete, read.own

    table = states(df)
    labels = {question: table[question].to_numpy(dtype=object) for question in QUESTIONS}
    if read.facts["counted"] != TRADES:  # the days of such a rule lie close together
        labels |= {question: bars_since_match(len(df), kept) for question in SINCE}
    has_volume = bool((df["volume"] > 0).any())
    ts = df["ts"].to_numpy(dtype=np.int64)
    returns = read.usable[1]
    data: dict = {
        **read.facts,
        "too_recent": len(kept) - len(complete),
        "matches": [
            {"bar": int(p), "return": float(r), "labels": {q: v[p] for q, v in labels.items()}}
            for p, r in zip(complete, own, strict=True)
        ],
        "mean": float(own.mean()),
        "usable": len(returns),
        "usable_mean": float(returns.mean()),
        "slices": slice_rows(ts, complete, read.usable, labels, np.random.default_rng(seed)),
        "questions": {q: w for q, w in _questions(labels).items() if has_volume or q != "volume"},
        "notes": [*read.facts["notes"], *lookahead_facts(read.facts["lookahead"])],
    }
    key = look_key(df, [KIND, symbol, kept, warmup, horizon, data["commission_pct"], seed])
    seen = cut_counts(data["lookahead"])
    record(KIND, data, len(data["slices"]), {"horizons": [horizon]}, key, lookahead=seen)
    return SetupLabResult(text=render_when(data), data=data)
