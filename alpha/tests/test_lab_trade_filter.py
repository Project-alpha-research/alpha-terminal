"""The trade filter run for real on made-up trades, in the lab; skipped where it is missing."""

from __future__ import annotations

import numpy as np
import pytest
from alpha_terminal.lab import lab_installed, run_lab
from alpha_terminal.trade_filter.table import FEATURES, past_folds, uniqueness

pytestmark = pytest.mark.skipif(not lab_installed(), reason="the lab is not installed here")


def ask(strength: float, seed: int = 1, changed_after: int | None = None) -> tuple[dict, dict]:
    """600 trades. The first column moves the outcome by `strength` spreads."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(600, len(FEATURES)))
    after = strength * x[:, 0] + rng.normal(size=600)
    if changed_after is not None:
        x[changed_after:] = 9.0
        after[changed_after:] *= -1
    first = np.arange(600) * 3
    last = first + 7
    question = {
        "x": x,
        "gained": (after > 0).astype(int),
        "weight": uniqueness(first, last),
        "folds": [[a.tolist(), b.tolist()] for a, b in past_folds(first, last)],
        "deals": 20,
        "seed": 7,
        "threads": 4,
    }
    return run_lab("trade_filter", question, 300), {"after": after}


def better(kept: np.ndarray, after: np.ndarray) -> float:
    """The mean of the kept trades less the mean of all trades read."""
    read = np.isfinite(kept)
    return float(after[read & (kept == 1)].mean() - after[read].mean())


def test_a_planted_reason_is_found_and_a_random_column_is_not() -> None:
    found, truth = ask(1.0)
    dealt = [better(one, truth["after"]) for one in found["kept_dealt"]]
    assert better(found["kept"], truth["after"]) > 0.5 > max(dealt)
    assert int(np.argmax(found["use"])) == 0
    assert abs(found["use"][FEATURES.index("random")]) < found["use"][0] / 5
    assert np.isnan(found["kept"][:240]).all() and np.isfinite(found["kept"][240:]).all()


def test_with_nothing_to_learn_the_kept_trades_are_like_the_dealt_ones() -> None:
    inside = 0
    for seed in range(5):
        found, truth = ask(0.0, seed)
        dealt = [better(one, truth["after"]) for one in found["kept_dealt"]]
        inside += min(dealt) <= better(found["kept"], truth["after"]) <= max(dealt)
    assert inside >= 4


def test_later_trades_move_no_earlier_chance() -> None:
    a, b = ask(1.0)[0], ask(1.0, changed_after=528)[0]
    np.testing.assert_array_equal(a["chance"][:528], b["chance"][:528])
