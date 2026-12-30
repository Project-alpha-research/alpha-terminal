"""`search_markets`: one fixed list of simple rules on single markets, one best rule for each.

Why it is built this way: a person who looks for an edge by hand tries some rules with one holding
time and misses the one beside them. This call reads the whole list on every market, and `luck.py`
says how often luck alone gives a best rule as good. All years are searched at once: in the trials
that found more than a search on the early years with a second look at the late ones. The earlier
and the recent years stand beside each find as a reading.

The markets are read together, so their numbers are corrected for each other (`hunt.correct`). No
line is drawn. The whole call is one ledger row, and each rule is a try at each market.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from time import monotonic

import numpy as np
import pandas as pd
from lse_terminal.providers import userdata

from alpha_terminal.engine.costs import cost_pct
from alpha_terminal.engine.data_flags import by_kind, largest_faults
from alpha_terminal.engine.looks import write_look
from alpha_terminal.engine.repeats import settings_key
from alpha_terminal.engine.split import last_third
from alpha_terminal.engine.state import call
from alpha_terminal.hunt.correct import corrected
from alpha_terminal.market_search.effects import Rule, every_rule
from alpha_terminal.market_search.luck import best_rule, next_returns, paid, sharpes_of
from alpha_terminal.market_search.report import render
from alpha_terminal.markets.universe import SMALL
from alpha_terminal.research.bars_store import BarsStoreError
from alpha_terminal.research.one_market import market_bars
from alpha_terminal.research.reading import ResearchError
from alpha_terminal.setup_lab.load import (
    MyData,
    SetupLabError,
    file_line,
    from_file,
    in_my_data,
    not_asked,
    which_files,
)
from alpha_terminal.setup_lab.many import markets_of
from alpha_terminal.setup_lab.scan import library_look_key
from alpha_terminal.terminal_api import TerminalApiError
from alpha_terminal.text import Reading, day

KIND = "market_search"
FEWEST_BARS = 500  # two years; many rules need one year before their first day
KEPT_SHARPES = 200  # of all tries, for the spread that the deflated Sharpe reads


def _names(markets: str | Sequence[str] | None, my_data: MyData) -> list[str]:
    """The markets the caller means. Without names, `my_data=True` is every price file there."""
    if markets is None or not len(markets):
        if my_data is not True:
            raise SetupLabError(
                'Name markets or a group such as "ETFs", or send my_data=True for all your files.'
            )
        names = [name for name in userdata.load_manifest() if in_my_data(name)]
        if not names:
            raise SetupLabError(which_files("markets"))
        return names
    if not isinstance(markets, str):
        return list(dict.fromkeys(markets))
    if from_file(markets, my_data):
        return [markets]
    try:
        held = [row["symbol"] for row in markets_of(markets)[1]]
    except SetupLabError:
        if markets.strip().lower() == SMALL:
            raise  # the library says why no test reads that group
        return [markets]  # no group has that name, so it is one market
    return held or [markets]


def _one(
    symbol: str, df: pd.DataFrame, cost: float, sides: tuple[int, ...]
) -> tuple[dict, np.ndarray]:
    """The best rule of one market with its figures, and the Sharpe a bar of every try."""
    rules, columns = every_rule(df)
    on, moves = columns[:-2], next_returns(df["open"])
    ts = df["ts"].to_numpy(dtype=np.int64)
    found = best_rule(on, np.array([rule.family for rule in rules]), moves, cost=cost, sides=sides)
    row = {
        "symbol": symbol,
        "bars": len(df),
        "bars_from": int(ts[0]),
        "bars_to": int(ts[-1]),
        "tries": len(rules) * len(sides),
        "p": 1.0,
        "swing": float(100 * moves.std()),
        "link": float(np.corrcoef(moves[:-1], moves[1:])[0, 1]) if moves.std() > 0 else 0.0,
        "words": "",
    }
    if found:
        rule: Rule = rules[found.rule]
        held, late = on[:, found.rule], ts[1:-1] >= last_third(ts[0], ts[-1])
        starts = np.flatnonzero(np.diff(held.astype(int), prepend=0) == 1)
        ends = np.flatnonzero(np.diff(held.astype(int), append=0) == -1)
        spans = [(int(ts[a + 1]), int(ts[b + 2])) for a, b in zip(starts, ends, strict=True)]
        row |= rule._asdict() | {
            "side": found.side,
            "p": found.p,
            "faults": largest_faults(df, spans),
            "whole": paid(held, moves, found.side, cost),
            "earlier": paid(held[~late], moves[~late], found.side, cost),
            "recent": paid(held[late], moves[late], found.side, cost),
        }
    sharpes = sharpes_of(on, moves)
    return row, np.concatenate([side * sharpes for side in sides])


def search_markets(
    markets: str | Sequence[str] | None = None,
    *,
    my_data: MyData = False,
    shorts: bool = False,
    commission_pct: float | None = None,
    seconds: float = 500,
) -> Reading:
    """The best simple rule of each market, and how often luck alone finds one as good.

    `markets` is a list of names, one name, or a group of the bars library ("stocks", "ETFs",
    "coins", "futures", "all"). With `my_data=True` they are your own price files, and without names
    all of them are read. `shorts=True` also reads each rule as a short. Give `run_python` a timeout
    of 600: the reading stops by itself after `seconds`, and the answer then names what is left.
    """
    started = monotonic()
    names = _names(markets, my_data)
    if stray := not_asked(my_data, names):
        raise SetupLabError(stray)
    with call(KIND) as state:
        pct, source = cost_pct({"commission_pct": commission_pct})
    sides = (1, -1) if shorts else (1,)
    rows, sharpes, looks, not_read, left = [], [], [], {}, []
    for place, symbol in enumerate(names):
        if monotonic() - started >= seconds:
            left = names[place:]
            break
        try:
            df = market_bars(symbol, my_data=my_data)
        except (SetupLabError, TerminalApiError, BarsStoreError, ResearchError) as error:
            not_read[symbol] = str(error)
            continue
        df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)].reset_index(drop=True)
        if len(df) < FEWEST_BARS:
            not_read[symbol] = f"{len(df)} daily bars; the search needs {FEWEST_BARS}."
            continue
        row, tried = _one(symbol, df, pct / 100, sides)
        prices = pd.util.hash_pandas_object(df[["ts", "open", "high", "low", "close"]], index=False)
        looks.append([symbol, hashlib.sha256(prices.to_numpy().tobytes()).hexdigest()[:16]])
        rows.append(row | {"file": from_file(symbol, my_data)})
        sharpes.append(tried[np.isfinite(tried)])
    data = {
        "markets": rows,
        "not_read": not_read,
        "left": left,
        "seconds": seconds,
        "shorts": shorts,
        "commission_pct": pct,
        "commission_from": source,
        "notes": list(state.notes),
    }
    if rows:
        fdr = corrected([row["p"] for row in rows], [True] * len(rows))
        for row, number in zip(rows, fdr, strict=True):
            row["corrected"] = float(number)
            row["search_luck"] = float(1 - (1 - row["p"]) ** len(rows))
        rows.sort(key=lambda row: (row["p"], row["symbol"]))
        data["faults"] = by_kind({row["symbol"]: row.get("faults", {}) for row in rows})
        data["run_id"], problem, data["repeat"] = _record(data, looks, np.concatenate(sharpes))
        data["notes"] += [problem] if problem else []
    return Reading(text=render(data), data=data)


def _record(data: dict, looks: list, sharpes: np.ndarray) -> tuple:
    rows, pct = data["markets"], data["commission_pct"]
    each = max(row["tries"] for row in rows)
    kept = np.quantile(sharpes, np.linspace(0, 1, min(KEPT_SHARPES, len(sharpes))))
    options = {"shorts": data["shorts"], "commission_pct": pct, "rules": each}
    # The markets that were read, because a search that ran out of time is a smaller one.
    asked = {
        "markets": sorted(row["symbol"] for row in rows),
        "files": sorted(row["symbol"] for row in rows if row["file"]),
        "shorts": data["shorts"],
        "commission_pct": pct,
    }
    return write_look(
        {
            "source": KIND,
            "kind": KIND,
            "symbol": "",
            "timeframe": "1d",
            "market": "",
            "symbols": [row["symbol"] for row in rows],
            "bars_from": min(row["bars_from"] for row in rows),
            "bars_to": max(row["bars_to"] for row in rows),
            "bar_count": sum(row["bars"] for row in rows),
            "look_key": library_look_key(KIND, [data["shorts"], pct, each], sorted(looks)),
            "settings_key": settings_key(KIND, **asked),
            "options": options,
            "costs": {"on": pct > 0, "pct": pct, "from": data["commission_from"]},
            "variants": each,
            "variant_sharpes": [round(float(s), 5) for s in kept],
            "labels": [] if pct > 0 else ["costs-off"],
            "error": None,
            "bars_note": file_line([row["symbol"] for row in rows if row["file"]]),
            "readings": {
                "best": [[r["symbol"], r["words"], r["p"]] for r in rows[:10]],
                "last_day": day(max(r["bars_to"] for r in rows)),
            },
        }
    )
