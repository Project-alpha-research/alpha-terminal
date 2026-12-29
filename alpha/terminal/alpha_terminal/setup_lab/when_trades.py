"""What was different at entry when the trades of a recorded run won, and when they lost?

The trades and the bars are the ones the run stored, so nothing is fetched and nothing runs again.
The slices are those of `states.py`, fixed before any result. A trade is put in the slices of the
last bar before its entry: an entry at the open cannot know the bar it is on. A trade that held no
money is left out and counted apart. A person can keep any slice as a new rule, so the look counts
each slice as one try on the market.

The assistant uses it for a question like "Why do some trades of run 12 win and others lose?".
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from alpha_terminal.engine.held import held_trades
from alpha_terminal.engine.recorded import (
    Reading,
    Recorded,
    RecordedError,
    load_run,
    record_look,
)
from alpha_terminal.engine.split import last_third
from alpha_terminal.setup_lab.report import day_text, render_when_trades
from alpha_terminal.setup_lab.states import QUESTIONS, states
from alpha_terminal.setup_lab.study import generator, part
from alpha_terminal.setup_lab.when import corrected, surprise


def entry_states(bars: pd.DataFrame, entries: np.ndarray) -> pd.DataFrame:
    """For each entry time, the labels of the newest bar before it; None where there is no bar."""
    before = np.searchsorted(bars["ts"].to_numpy(dtype=np.int64), entries, side="left") - 1
    # Position -1 is no bar; `reindex` leaves its row empty where `iloc` would take the last bar.
    found = states(bars.reset_index(drop=True)).reindex(before).reset_index(drop=True)
    return found.astype(object).where(found.notna(), None)


def recent_entries(ts: np.ndarray, entries: np.ndarray, split_day: str | None) -> np.ndarray:
    """Which entries are in the recent part: from the run's own split day, or the last third."""
    if split_day:
        return np.array([day_text(int(entry)) >= split_day for entry in entries], dtype=bool)
    return entries >= last_third(ts[0], ts[-1])


def _figures(returns: np.ndarray, pnl: np.ndarray, recent: np.ndarray) -> dict:
    return {
        "n": len(returns),
        "winners": int((pnl > 0).sum()),
        "losers": int((pnl < 0).sum()),
        "share": float((pnl > 0).mean()),
        "mean": float(returns.mean()),
        "earlier": part(returns[~recent]),
        "recent": part(returns[recent]),
    }


def trade_rows(
    labels: pd.DataFrame,
    returns: np.ndarray,
    pnl: np.ndarray,
    recent: np.ndarray,
    rng: np.random.Generator,
) -> list[dict]:
    """One row per slice that holds a trade, in the fixed order of the questions."""
    rows = []
    for question, words in QUESTIONS.items():
        at_entry = labels[question].to_numpy(dtype=object)
        for word in words:
            mine = at_entry == word
            if not mine.any():
                continue
            rows.append(
                {
                    "question": question,
                    "label": word,
                    **_figures(returns[mine], pnl[mine], recent[mine]),
                    "others": part(returns[~mine])["mean"],
                    "p": surprise(returns[mine], returns, rng),
                }
            )
    for row, value in zip(rows, corrected([row["p"] for row in rows]), strict=True):
        row["corrected_p"] = value
    return rows


def _read(rec: Recorded, trades: list[Mapping], empty: int) -> dict:
    """Every figure of the answer; returns are fractions, as in the other Setup Lab results."""
    entries = np.array([trade["entry_ts"] for trade in trades], dtype=np.int64)
    pnl = np.array([trade["pnl"] for trade in trades])
    returns = np.array([trade["pnl_pct"] for trade in trades]) / 100
    ts = rec.bars["ts"].to_numpy(dtype=np.int64)
    split_day = (rec.row.get("readings") or {}).get("alphaSplitDate")
    recent = recent_entries(ts, entries, split_day)
    labels = entry_states(rec.bars, entries)
    has_state = entries > ts[0]
    has_volume = bool((rec.bars["volume"] > 0).any())
    return {
        "headline": rec.headline(),
        "timeframe": rec.market[1],
        "long": sum(trade["direction"] == "long" for trade in trades),
        "short": sum(trade["direction"] == "short" for trade in trades),
        "empty": empty,
        "no_state": int((~has_state).sum()),
        "split_day": split_day,
        "all": _figures(returns, pnl, recent),
        "slices": trade_rows(labels, returns, pnl, recent, generator(f"when-trades:{rec.run}")),
        "matches": [{"labels": row} for row in labels[has_state].to_dict("records")],
        "questions": {q: w for q, w in QUESTIONS.items() if has_volume or q != "volume"},
    }


def when_trades(run: int) -> Reading:
    """The trades of the recorded backtest `run` over fixed slices of the bar before each entry."""
    try:
        rec = load_run(run)
    except RecordedError as error:
        return Reading(str(error), {})
    if not rec.result["trades"]:
        # Nothing was looked at, so there is no try to record.
        return Reading(f"Run {run} made no trades, so there is nothing to compare.", {})
    trades, empty = held_trades(rec.result, rec.cost_pct / 100)
    # The rule keeps a trade that stands alone, also when the script gave it a size of 0.
    if not any(trade.get("qty", 1) for trade in trades):
        return Reading(f"No trade of run {run} held any money, so there is nothing to compare.", {})
    data = _read(rec, trades, empty)
    recorded = record_look(rec.row, "when_trades", {}, variants=len(data["slices"]))
    return Reading(f"{render_when_trades(data)}\n{recorded}", data)
