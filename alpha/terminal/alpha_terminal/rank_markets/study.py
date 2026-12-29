"""Rank the markets of the bars library with a model, and read it only on years it has not seen.

The model is LightGBM on Qlib's own Alpha158 features and runs in the lab, a separate environment
(`alpha_terminal.lab`), so the terminal never loads it. This side chooses the days, turns the
scores into readings and writes the one ledger row. A few more models learn the same bars with
their labels shuffled (each market is taught another market's outcomes), and stand beside the first
on every figure: what they show is what this method shows when there is nothing to find.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from alpha_terminal.engine.clean import group_contracts
from alpha_terminal.engine.costs import cost_pct
from alpha_terminal.engine.data_flags import panel_faults
from alpha_terminal.engine.state import call
from alpha_terminal.lab import LabError, run_lab
from alpha_terminal.rank_markets.folds import days_needed, today_fold, yearly_folds
from alpha_terminal.rank_markets.ledger import record_call
from alpha_terminal.rank_markets.race import race, race_names
from alpha_terminal.rank_markets.reading import MIN_MARKETS, Series, figures, read_scores
from alpha_terminal.rank_markets.report import OWN_LIST, render
from alpha_terminal.research.bars_store import ResearchPanel, load_panel
from alpha_terminal.research.reading import ResearchError, whole
from alpha_terminal.setup_lab.load import not_in_a_ranking
from alpha_terminal.text import Reading, day

FIELDS = ("open", "high", "low", "close", "volume")
THREADS = 4
DEALS = 5  # models with shuffled labels: one alone could be a lucky or an unlucky deal
SECONDS = 540.0  # the assistant's run_python stops at 600
MAX_SEED = 2**31 - 1  # the largest LightGBM takes
NAMED = 10


def _named(symbols: Sequence[str]) -> str:
    more = f" and {len(symbols) - NAMED} more" if len(symbols) > NAMED else ""
    return ", ".join(str(s)[:20] for s in symbols[:NAMED]) + more


def _trading_days(close: pd.DataFrame) -> pd.Series:
    """True on the days most of the markets traded.

    A file that was not refreshed since the cleaner drops them can still hold a stub bar on an
    exchange holiday. Such a day would put a hole in every other market's windows. The count is
    against the markets that had begun by that day, so a market that begins later changes nothing
    before it.
    """
    begun = close.notna().cummax().sum(axis=1)
    return close.notna().sum(axis=1) * 2 >= begun


def _bars(
    panel: ResearchPanel, horizon: int, named: bool
) -> tuple[dict[str, pd.DataFrame], list[str]]:
    """The bars to rank and what was left out; `named` when the caller chose the markets."""
    notes = []
    files = not_in_a_ranking(panel.missing) if named else ""
    if panel.missing:
        notes.append(f"Not in the bars library: {_named(panel.missing)}. {files}".rstrip())
    if panel.short:
        notes.append(f"{len(panel.short)} markets with fewer than 250 days are left out.")
    if len(panel.markets) < MIN_MARKETS:
        few = (
            f"Ranking needs at least {MIN_MARKETS} markets in the bars library; it holds "
            f"{len(panel.markets)} of those asked for. Run alpha-terminal scan to fill it. {files}"
        )
        raise ResearchError(few.rstrip())
    classes = {m.asset_class for m in panel.markets}
    traded = panel.close
    if "crypto" in classes and len(classes) > 1:
        # Crypto trades on weekends, the others do not: the list then keeps the others' days.
        traded = panel.close[[m.symbol for m in panel.markets if m.asset_class != "crypto"]]
        notes.append("Crypto is read on the other markets' trading days only.")
    keep = _trading_days(traded) & traded.notna().any(axis=1)
    if not keep.all():
        notes.append(f"{int((~keep).sum())} days when most of the markets were shut are left out.")
    frames = {name: getattr(panel, name)[keep] for name in FIELDS}
    needed = days_needed(horizon) + horizon + 3
    if int(keep.sum()) < needed:
        raise ResearchError(
            f"The bars hold {int(keep.sum())} days; the model needs at least {needed} days to "
            "learn from before the first day it can be read on."
        )
    return frames, notes


def _question(frames: dict[str, pd.DataFrame], horizon: int, seed: int) -> dict:
    days = frames["close"].index
    return {
        "bars": {name: frame.to_numpy(dtype=np.float64) for name, frame in frames.items()},
        "horizon": horizon,
        "seed": seed,
        "threads": THREADS,
        "deals": DEALS,
        "folds": yearly_folds(days, horizon),
        "today": today_fold(days, horizon),
    }


def _one_score_days(scores: np.ndarray) -> float:
    """Share of the scored days on which every market got the same score: nothing was learned."""
    known = scores[np.isfinite(scores).any(axis=1)]
    return float((np.nanmax(known, axis=1) == np.nanmin(known, axis=1)).mean())


def _today(scores: np.ndarray, symbols: Sequence[str]) -> list[str]:
    """The markets with a bar on the last day, the highest score first, equal scores by name."""
    held = np.flatnonzero(np.isfinite(scores))
    return [symbols[i] for i in held[np.argsort(-scores[held], kind="stable")]]


def _readings(scores: dict, opened: pd.DataFrame, data: dict) -> dict:
    """What followed the scores of the model, and of each model with shuffled labels."""
    horizon, rate, seed = data["horizon"], data["commission_pct"] / 100, data["seed"]

    def read(one: np.ndarray) -> tuple[pd.DatetimeIndex, dict[str, Series]]:
        prices = opened.to_numpy(dtype=np.float64)
        return read_scores(one, prices, opened.index, horizon, rate, seed)

    days, real = read(scores["scores"])
    if not real:
        raise ResearchError("No day of these bars has an outcome to read yet.")
    dealt = [read(one)[1] for one in scores["shuffled"]]
    corr = pd.Series(real["rank_corr"].values, index=days)
    return {
        "read_from": int(days[0].timestamp()),
        "read_to": int(days[-1].timestamp()),
        "read_days": len(days),
        "real": figures(real, horizon),
        "shuffled": {name: [one[name].mean() for one in dealt] for name in real},
        "by_year": {int(y): float(v) for y, v in corr.groupby(corr.index.year).mean().items()},
        "one_score_days": (
            _one_score_days(scores["scores"]),
            float(np.mean([_one_score_days(one) for one in scores["shuffled"]])),
        ),
    }


def _share(part: float) -> str:
    return "under 1%" if 0 < part < 0.01 else f"{part:.0%}"


def _facts(data: dict) -> list[str]:
    facts, real = [], data["real"]
    if real["rank_corr"]["range"] is None:
        facts.append("The days read are too few for a range: fewer than three times the horizon.")
    for name, words in (
        ("rank_corr", "The rank correlation cannot be told apart from 0."),
        (
            "top_less_all",
            "The top third cannot be told apart from holding all the markets equally.",
        ),
    ):
        span = real[name]["range"]
        if span and span[0] <= 0 <= span[1]:
            facts.append(words)
    own, dealt = data["one_score_days"]
    if own or dealt:
        facts.append(
            f"The same score for every market, so a list drawn by chance: on {_share(own)} of the "
            f"days for the model, on {_share(dealt)} for the models with shuffled labels."
        )
    lost = "lost money after costs" if data["commission_pct"] else "lost money, not after costs"
    facts += [
        f"The {words} {lost}."
        for name, words in (("top", "top third"), ("bottom", "bottom third"))
        if real[name]["mean"] < 0
    ]
    if data["no_bar"]:
        facts.append(
            f"No bar on {day(data['bars_to'])}, so not in the ranking of that day: "
            f"{_named(data['no_bar'])}."
        )
    return facts


def rank_markets(
    horizon: int = 5,
    *,
    models: Sequence[str] | None = None,
    asset_class: str | None = "stock",
    symbols: Sequence[str] | None = None,
    commission_pct: float | None = None,
    seed: int = 7,
    seconds: float = SECONDS,
) -> Reading:
    """Score the library's markets by what the model expects over the next `horizon` days.

    `print(rank_markets())` ranks the stocks. Name `symbols` to rank a list of your own (their
    class then does not matter).

    `print(rank_markets(models=["momentum", "linear", "lightgbm", "xgboost", "catboost"]))` asks if
    a model beats plain momentum: each line is read on the same unseen days, and no list of today is
    made.
    """
    horizon, seed = whole(horizon, "horizon", 1), whole(seed, "seed", 0, MAX_SEED)
    lines = None if models is None else race_names(models)
    if isinstance(symbols, str):
        symbols = [symbols]  # one name, not a list of letters
    with call("rank_markets") as state:
        pct, source = cost_pct({"commission_pct": commission_pct})
    panel = load_panel(None if symbols is not None else asset_class, symbols)
    frames, notes = _bars(panel, horizon, symbols is not None)
    days, names = frames["close"].index, [m.symbol for m in panel.markets]
    data = {
        # The name of a group in the ledger, so this try counts beside a panel test of the group.
        "market": OWN_LIST if symbols is not None else f"PANEL:{asset_class or 'all'}",
        "symbols": names,
        "horizon": horizon,
        "seed": seed,
        "commission_pct": pct,
        "commission_from": source,
        "bars_from": int(days[0].timestamp()),
        "bars_to": int(days[-1].timestamp()),
        "bar_count": len(days),
        "faults": panel_faults(panel.close),
        "contracts": group_contracts("" if symbols is not None else asset_class or "", names),
    }
    question = _question(frames, horizon, seed)
    if lines is not None:
        return race(lines, frames, question, data | {"notes": [*state.notes, *notes]}, seconds)
    try:
        scores = run_lab("rank_markets", question, seconds)
    except LabError as error:
        record_call(frames["close"], data, error)
        raise
    data |= {"folds": question["folds"], "fits": scores["fits"]}
    data |= _readings(scores, frames["open"], data)
    held = np.isfinite(scores["today"])
    data["no_bar"] = [n for n, known in zip(names, held, strict=True) if not known]
    data["ranking"] = _today(scores["today"], names)
    data["today_scores"] = {n: float(v) for n, v in zip(names, scores["today"], strict=True)}
    data["notes"] = [*state.notes, *notes, *_facts(data)]
    data["recorded"] = record_call(frames["close"], data)
    return Reading(render(data), data)
