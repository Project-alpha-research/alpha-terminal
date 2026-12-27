"""One answer to "does this setup work on other markets too?", from the bars library.

It reads every market but the small stocks: they are read once a week, so their bars can be old.
Every match is set beside random dates of its own market, so a market that only drifted up adds
nothing. The matches are then pooled by class, never over all classes: stocks, ETFs and coins move
for different reasons, and 300 stocks would hide 6 coins. Many markets match on the same days, so
the range comes from `blocks.py`, which draws days again and not rows. A market that cannot be used
is counted and never stops the others. The whole call is one ledger row.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from alpha_terminal.engine.costs import cost_pct
from alpha_terminal.engine.state import call
from alpha_terminal.home.universe import SMALL
from alpha_terminal.research.bars_store import index
from alpha_terminal.setup_lab.blocks import DAY_SECONDS, block_days, mean_range
from alpha_terminal.setup_lab.controls import sample_dates
from alpha_terminal.setup_lab.load import SetupLabError
from alpha_terminal.setup_lab.many_report import GROUP_WORDS, render_many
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
    check_lookahead,
    complete_returns,
    forward_returns,
    generator,
    part,
    plain_facts,
    record,
)

MARKET_DRAWS = 200
CHECKED_MARKETS = 3
# A smaller difference is rounding: on flat bars every date returns the same.
ROUNDING = 1e-12
MONDAY = 3  # 1970-01-01 was a Thursday; so many days later, day 0 of a week is a Monday


def markets_of(group: str) -> tuple[str, list[dict]]:
    """The class the caller means, and the library's markets of it."""
    held = index()
    asked = str(group).strip().lower()
    classes = {words.lower(): name for name, words in GROUP_WORDS.items()} | {"coin": "crypto"}
    asked = classes.get(asked, asked)
    if asked == SMALL:
        raise SetupLabError(
            "setup_many does not read the small stocks, because their bars can be a week old. "
            f'To rank them, use panel_test with asset_class="{SMALL}".'
        )
    if asked == "all" or not held:
        return asked, held
    chosen = [row for row in held if row.get("asset_class") == asked]
    if not chosen:
        raise SetupLabError(
            f"The bars library holds no markets of the group {group!r}. "
            f"Ask for one of: all, {', '.join(GROUP_WORDS.get(c, c) for c in _classes(held))}."
        )
    return asked, chosen


def _classes(rows: list[dict]) -> list[str]:
    """The classes of these markets: stocks, ETFs and coins first, then the others by name."""
    order = list(GROUP_WORDS)
    found = {row.get("asset_class") or "" for row in rows}
    return sorted(found, key=lambda c: (order.index(c) if c in order else len(order), c))


def _market(read: MarketRead, warmup: int, horizons: Sequence[int], pct: float) -> dict:
    """One market: what each complete match returned, and the mean of its own random dates."""
    ts = read.df["ts"].to_numpy(dtype=np.int64)
    figures = {}
    for h in horizons:
        eligible = forward_returns(read.df, warmup, h, pct)
        complete, own = complete_returns(read.matches, eligible, len(ts), h)
        random_mean = None
        if len(complete):
            positions, returns = eligible
            rng = generator(f"{read.symbol}|{h}|{SEED}")
            picked = sample_dates(positions, len(complete), rng, MARKET_DRAWS)
            random_mean = float(returns[picked - positions[0]].mean())
        figures[h] = {
            "match_ts": ts[complete].tolist(),
            "entry_ts": ts[complete + 1].tolist(),
            "returns": own.tolist(),
            "random_mean": random_mean,
        }
    return {
        "symbol": read.symbol,
        "asset_class": read.asset_class,
        "bars_from": int(ts[0]),
        "bars_to": int(ts[-1]),
        "match_bars": read.matches,
        "horizons": figures,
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
    earlier = entry < first + (last - first) * 2 / 3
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
        "range": limits,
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


def setup_many(
    rule: Rule,
    group: str = "all",
    *,
    warmup: int = 0,
    horizons: Sequence[int] = (5, 20),
    name: str = "setup",
    commission_pct: float | None = None,
    seconds: float = 500,
) -> SetupLabResult:
    """What happened after `rule` on every market of the bars library, each class apart.

    The small stocks are left out: they are read once a week, and `panel_test` ranks them.
    For the question "Does this setup work on other markets too?". `rule(df)` and `warmup` are
    those of `setup_lab`; `group` is "all", "stocks", "ETFs", "coins" or another class the library
    holds. Give `run_python` a timeout of 600: the reading stops by itself after `seconds`, and the
    answer then says how many markets are left.
    """
    horizons = tuple(dict.fromkeys(horizons))
    if warmup < 0 or not horizons or any(h < 1 for h in horizons):
        raise SetupLabError(
            "warmup must be 0 or more, and horizons one or more numbers of 1 or more."
        )
    group, held = markets_of(group)
    if not held:
        return SetupLabResult(text=EMPTY, data={"markets": 0, "groups": {}})
    with call("setup_many") as state:
        pct, source = cost_pct({"commission_pct": commission_pct})
    markets: list[dict] = []
    most: dict[str, list[MarketRead]] = {}

    def use(read: MarketRead) -> None:
        markets.append(_market(read, warmup, horizons, pct))
        ranked = [*most.get(read.asset_class, []), read]
        ranked.sort(key=lambda r: -len(r.matches))
        most[read.asset_class] = ranked[:CHECKED_MARKETS]

    data = read_library(held, rule, warmup, use, seconds)
    settings = [group, list(horizons), warmup, pct]
    key = library_look_key("setup_many", settings, data.pop("looks"))
    groups = _classes(markets)
    data |= {
        "symbol": "library",
        "name": name,
        "group": group,
        "warmup": warmup,
        "seconds": seconds,
        "seed": SEED,
        "commission_pct": pct,
        "commission_from": source,
        "last_day": max(row["last"] for row in index()),
        "notes": list(state.notes),
        "groups": {
            g: _group([m for m in markets if m["asset_class"] == g], g, horizons, pct)
            for g in groups
        },
        "lookahead": {
            r.symbol: check_lookahead(r.df, rule, r.mask, r.matches)
            for g in groups
            for r in most[g]
            if r.matches
        },
        "per_market": markets,
    }
    if markets:  # with no market read nothing was tried
        options = {"group": group, "name": name, "horizons": list(horizons)}
        data["tries"] = len(markets) * len(horizons)
        record("setup_many", data, data["tries"], options, key)
    return SetupLabResult(text=render_many(data), data=data)
