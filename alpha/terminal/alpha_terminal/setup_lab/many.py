"""One answer to "does this setup work on other markets too?", from the bars library.

It reads every market but the small stocks: they are read once a week, so their bars can be old.
Every match is set beside random dates of its own market, so a market that only drifted up adds
nothing. The matches are then pooled by class, never over all classes: stocks, ETFs and coins move
for different reasons, and 300 stocks would hide 6 coins. Many markets match on the same days, so
the range comes from `blocks.py`, which draws days again and not rows. A market that cannot be used
is counted and never stops the others. The whole call is one ledger row.

The group "crypto-wide" reads coins from the owner's files, also those that left, because a setup on
coins that still trade looks better than it was. Two extra readings stand beside it: the coins that
still trade alone, and all coins with a total loss where a coin left before the horizon ended.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from alpha_terminal.engine.costs import cost_pct
from alpha_terminal.engine.data_flags import largest_faults
from alpha_terminal.engine.split import last_third
from alpha_terminal.engine.state import call
from alpha_terminal.home.universe import SMALL
from alpha_terminal.research.bars_store import index, listed, stored_bars
from alpha_terminal.research.coins import load_coin
from alpha_terminal.research.crypto_wide import LEFT, MERGED_WORD, TRADING, WidePanel, wide_panel
from alpha_terminal.setup_lab.ahead import check_lookahead, cut_counts
from alpha_terminal.setup_lab.blocks import DAY_SECONDS, block_days, mean_range
from alpha_terminal.setup_lab.controls import (
    FEW_MATCHES,
    ROUNDING,
    SPACING,
    TRADES,
    counted_as,
    kept_matches,
    match_list,
    sample_dates,
)
from alpha_terminal.setup_lab.facts import plain_facts
from alpha_terminal.setup_lab.load import SetupLabError
from alpha_terminal.setup_lab.many_report import GROUP_WORDS, WIDE, render_many
from alpha_terminal.setup_lab.scan import (
    EMPTY,
    SEED,
    MarketRead,
    library_look_key,
    read_library,
)
from alpha_terminal.setup_lab.study import (
    Rule,
    SetupLabResult,
    complete_returns,
    each_horizon,
    forward_returns,
    generator,
    match_spans,
    part,
    record,
)

MARKET_DRAWS = 200
CHECKED_MARKETS = 3
MONDAY = 3  # 1970-01-01 was a Thursday; so many days later, day 0 of a week is a Monday


def markets_of(group: str, *also: str) -> tuple[str, list[dict]]:
    """The class the caller means, and the library's markets of it.

    `also` names the groups the caller reads from elsewhere, for the sentence of the error.
    """
    held = index()
    asked = str(group).strip().lower()
    classes = {words.lower(): name for name, words in GROUP_WORDS.items()} | {"coin": "crypto"}
    asked = classes.get(asked, asked)
    if asked == SMALL:
        raise SetupLabError(
            "A test of the library does not read the small stocks, because their bars can be a "
            f'week old. To rank them, use panel_test with asset_class="{SMALL}".'
        )
    if asked == "all" or not held:
        return asked, held
    chosen = [row for row in held if row.get("asset_class") == asked]
    if not chosen:
        known = ["all", *(GROUP_WORDS.get(c, c) for c in _classes(held)), *also]
        raise SetupLabError(
            f"The bars library holds no markets of the group {group!r}. "
            f"Ask for one of: {', '.join(known)}."
        )
    return asked, chosen


def _classes(rows: list[dict]) -> list[str]:
    """The classes of these markets: stocks, ETFs and coins first, then the others by name."""
    order = list(GROUP_WORDS)
    found = {row.get("asset_class") or "" for row in rows}
    return sorted(found, key=lambda c: (order.index(c) if c in order else len(order), c))


@dataclass(frozen=True)
class _Usable:
    """One market as it was read, with its usable returns at each horizon.

    The way to count is that of the whole class, so the figures wait until every market is read.
    """

    read: MarketRead
    state: str  # that of a coin in the wide group
    eligible: dict[int, tuple[Any, Any]]


def _figures(
    read: MarketRead, eligible: tuple[Any, Any], horizon: int, way: str, kept: list[int]
) -> dict:
    """What each complete match returned, and the mean of the market's own random dates."""
    ts = read.df["ts"].to_numpy(dtype=np.int64)
    complete, own = complete_returns(kept, eligible)
    random_mean = None
    if len(complete):
        positions, returns = eligible
        rng = generator(f"{read.symbol}|{horizon}|{SEED}")
        spacing = horizon if way == TRADES else SPACING
        picked = sample_dates(positions, len(complete), rng, MARKET_DRAWS, spacing)
        random_mean = float(returns[picked - positions[0]].mean())
    return {
        "match_ts": ts[complete].tolist(),
        "entry_ts": ts[complete + 1].tolist(),
        "returns": own.tolist(),
        "random_mean": random_mean,
    }


def _total_loss(
    one: _Usable, horizon: int, pct: float, way: str, kept: list[int]
) -> tuple[dict, int]:
    """The same figures when a horizon that passes the last bar loses all; how many matches do.

    The random dates lose all in the same way, or the difference would compare two exits.
    """
    positions, returns = one.eligible[horizon]
    past_end = positions + horizon >= len(one.read.df)
    worst = np.where(past_end, -1 - 2 * pct / 100, returns)
    hit = int(np.isin(kept, positions[past_end]).sum())
    return _figures(one.read, (positions, worst), horizon, way, kept), hit


def _has_ended(state: str) -> bool:
    return state in (LEFT, MERGED_WORD)


def _market(one: _Usable, pct: float, way: str) -> dict:
    """One market at each horizon, its matches counted in the way of its class."""
    read, state = one.read, one.state
    ts = read.df["ts"].to_numpy(dtype=np.int64)
    figures, harsh, past_end = {}, {}, {}
    spans: list[tuple[int, int]] = []
    for h, eligible in one.eligible.items():
        kept = kept_matches(read.true_bars, way, h)
        figures[h] = harsh[h] = _figures(read, eligible, h, way, kept)
        past_end[h] = 0
        if state == LEFT:
            harsh[h], past_end[h] = _total_loss(one, h, pct, way, kept)
        spans += match_spans(ts, kept, [h], ended=_has_ended(state))
    return {
        "symbol": read.symbol,
        "asset_class": read.asset_class,
        "bars_from": int(ts[0]),
        "bars_to": int(ts[-1]),
        "match_bars": match_list(read.true_bars, way),
        "horizons": figures,
        "faults": largest_faults(read.df, spans),
        **({"state": state, "total_loss": harsh, "past_end": past_end} if state else {}),
    }


def _pooled(markets: list[dict], horizon: int, group: str) -> tuple[dict, dict]:
    """The figures of one group at one horizon, and the mean difference in each calendar year."""
    held = [m["horizons"][horizon] for m in markets if m["horizons"][horizon]["returns"]]
    if not held:
        none = dict.fromkeys(("mean", "random_mean", "diff", "range", "share_above"))
        parts = {"earlier": part(np.array([])), "recent": part(np.array([]))}
        return {"n": 0, "markets": 0, "weeks": 0, "blocks": 0, **none, **parts}, {}
    ts, entry, own = (
        np.concatenate([m[key] for m in held]) for key in ("match_ts", "entry_ts", "returns")
    )
    sizes = [len(m["returns"]) for m in held]
    # Repeated once per match, so each market weighs as much as it has matches.
    random_means = np.repeat([m["random_mean"] for m in held], sizes)
    diff = own - random_means
    diff[np.abs(diff) < ROUNDING] = 0.0
    above = [d.mean() > 0 for d in np.split(diff, np.cumsum(sizes)[:-1])]
    first, last = min(m["bars_from"] for m in markets), max(m["bars_to"] for m in markets)
    # The split reading of `horizon_figures`, over the time of the whole group.
    earlier = entry < last_third(first, last)
    limits, blocks = mean_range(ts, diff, block_days(horizon), f"many|{group}|{horizon}|{SEED}")
    years = pd.DatetimeIndex(pd.to_datetime(ts, unit="s")).year.to_numpy()
    return {
        "n": len(own),
        "markets": len(held),
        "weeks": len(np.unique((ts // DAY_SECONDS + MONDAY) // 7)),
        "blocks": blocks,
        "mean": float(own.mean()),
        "random_mean": float(random_means.mean()),
        "diff": float(diff.mean()),
        "range": limits if len(own) >= FEW_MATCHES else None,
        "share_above": float(np.mean(above)),
        "earlier": part(diff[earlier]),
        "recent": part(diff[~earlier]),
    }, {int(year): part(diff[years == year]) for year in np.unique(years)}


def _group(markets: list[dict], group: str, horizons: Sequence[int], pct: float) -> dict:
    pooled = {h: _pooled(markets, h, group) for h in horizons}
    rows = {h: row for h, (row, _) in pooled.items()}
    return {
        "markets": len(markets),
        "horizons": rows,
        "years": pooled[horizons[0]][1],
        "facts": {h: plain_facts(row, pct) for h, row in rows.items()},
    }


def _sides(markets: list[dict], group: str, horizons: Sequence[int]) -> dict:
    """The two readings beside all coins: those that still trade, and all with a total loss."""
    trading = [m for m in markets if m["state"] == TRADING]
    harsh = [m | {"horizons": m["total_loss"]} for m in markets]
    return {
        h: {
            "trading": _pooled(trading, h, group)[0],
            "total_loss": _pooled(harsh, h, group)[0],
            "past_end": sum(m["past_end"][h] for m in markets),
        }
        for h in horizons
    }


def _faults(markets: list[dict]) -> dict[str, list[dict]]:
    """The markets with a jump and those with a gap, the largest first."""
    return {
        kind: sorted(
            ({"symbol": m["symbol"], **m["faults"][kind]} for m in markets if kind in m["faults"]),
            key=lambda fault: -abs(fault["size"]),
        )
        for kind in ("jump", "gap")
    }


def _coin_rows(panel: WidePanel) -> list[dict]:
    """The coins of the files in the shape of the library's own rows."""
    return [
        {"symbol": name, "asset_class": "crypto", "last": f"{coin.last:%Y-%m-%d}"}
        for name, coin in panel.coins.items()
    ]


def pool_markets(
    held: list[dict],
    rule_for: Callable[[str], Rule],
    *,
    warmup: int,
    horizons: Sequence[int],
    pct: float,
    seconds: float = math.inf,
    load: Callable[[str], pd.DataFrame] = stored_bars,
    state_of: Callable[[str], str] = lambda symbol: "",
) -> dict:
    """The figures of `setup_many` for these markets, each with its own rule; no ledger row.

    The caller writes the row, because only it knows what was looked at side by side. `looks` holds
    the matches of each market, for `library_look_key`. `load` gives the bars of a market, and
    `state_of` the state of a coin in the wide group.
    """
    read_all: list[_Usable] = []

    def use(read: MarketRead) -> None:
        state = state_of(read.symbol)
        ended = _has_ended(state)
        eligible = {h: forward_returns(read.df, warmup, h, pct, ended=ended) for h in horizons}
        read_all.append(_Usable(read, state, eligible))

    data = read_library(held, rule_for, warmup, use, seconds, load)
    classes: dict[str, list[_Usable]] = {}
    for one in read_all:
        classes.setdefault(one.read.asset_class, []).append(one)
    # The matches of a class are pooled, so they are all counted in one way.
    ways = {g: counted_as(*(one.read.true_bars for one in ones)) for g, ones in classes.items()}
    markets = [_market(one, pct, ways[one.read.asset_class]) for one in read_all]
    groups = {
        g: _group([m for m in markets if m["asset_class"] == g], g, horizons, pct)
        | {"counted": ways[g]}
        for g in _classes(markets)
    }
    pairs = sorted(zip(read_all, markets, strict=True), key=lambda p: -len(p[1]["match_bars"]))
    most = [
        p for g in groups for p in [q for q in pairs if q[1]["asset_class"] == g][:CHECKED_MARKETS]
    ]
    return data | {
        "looks": [[m["symbol"], m["bars_to"], m["match_bars"]] for m in markets],
        "groups": groups,
        "lookahead": {
            m["symbol"]: check_lookahead(
                one.read.df, rule_for(m["symbol"]), one.read.mask, m["match_bars"]
            )
            for one, m in most
            if m["match_bars"]
        },
        "faults": _faults(markets),
        "per_market": markets,
    }


def setup_many(
    rule: Rule,
    group: str = "all",
    *,
    warmup: int = 0,
    horizons: int | Sequence[int] = (5, 20),
    name: str = "setup",
    commission_pct: float | None = None,
    seconds: float = 500,
) -> SetupLabResult:
    """What happened after `rule` on every market of the bars library, each class apart.

    The small stocks are left out: they are read once a week, and `panel_test` ranks them.
    For the question "Does this setup work on other markets too?". `rule(df)` and `warmup` are
    those of `setup_lab`; `group` is "all", "stocks", "ETFs", "coins" or another class the library
    holds. "crypto-wide" reads coins from files on this computer, also those that left Binance.
    Give `run_python` a timeout of 600: the reading stops by itself after `seconds`, and the answer
    then says how many markets are left.
    """
    horizons = each_horizon(horizons)
    if warmup < 0 or not horizons or any(h < 1 for h in horizons):
        raise SetupLabError(
            "warmup must be 0 or more, and horizons one or more numbers of 1 or more."
        )
    panel = wide_panel() if str(group).strip().lower() == WIDE else None
    group, held = (WIDE, _coin_rows(panel)) if panel else markets_of(group, WIDE)
    if not held:
        return SetupLabResult(text=EMPTY, data={"markets": 0, "groups": {}})
    with call("setup_many") as state:
        pct, source = cost_pct({"commission_pct": commission_pct})
    coins: dict[str, Any] = {}
    if panel:
        coins["load"] = partial(load_coin, panel=panel)
        coins["state_of"] = lambda symbol: panel.coins[symbol].state
    data = pool_markets(
        held,
        lambda symbol: rule,
        warmup=warmup,
        horizons=horizons,
        pct=pct,
        seconds=seconds,
        **coins,
    )
    markets = data["per_market"]
    settings = [group, list(horizons), warmup, pct]
    key = library_look_key("setup_many", settings, data.pop("looks"))
    data |= {
        "symbol": "library",
        "name": name,
        "group": group,
        "warmup": warmup,
        "seconds": seconds,
        "seed": SEED,
        "commission_pct": pct,
        "commission_from": source,
        "last_day": max(row["last"] for row in (held if panel else index())),
        # A question on coins or funds alone leaves no stock out.
        "small": len(listed(group=SMALL)) if group in ("all", "stock") else 0,
        "notes": list(state.notes),
    }
    if panel and markets:
        data["groups"]["crypto"]["sides"] = _sides(markets, "crypto", horizons)
    if markets:  # with no market read nothing was tried
        options = {"group": group, "name": name, "horizons": list(horizons)}
        data["tries"] = len(markets) * len(horizons)
        seen = cut_counts(*data["lookahead"].values())
        record("setup_many", data, data["tries"], options, key, lookahead=seen)
    return SetupLabResult(text=render_many(data), data=data)
