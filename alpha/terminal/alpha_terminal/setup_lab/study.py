"""What happened after a setup: the matches, their forward returns, random dates beside them.

The rule is the caller's own code, so it is checked twice: its answers must be one True or False
per bar, and `ahead.py` reruns it on changed copies of the bars to flag a rule that reads later
ones. The flag changes nothing else, because a problem is a sentence on the result and never a
withheld one. Each horizon is one try in the run ledger.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd

from alpha_terminal.engine.clean import contract_note, dividend_note
from alpha_terminal.engine.costs import cost_pct
from alpha_terminal.engine.data_flags import data_flags
from alpha_terminal.engine.ledger import market_key
from alpha_terminal.engine.looks import write_look
from alpha_terminal.engine.split import last_third
from alpha_terminal.engine.state import call
from alpha_terminal.engine.trials import SUSPECT
from alpha_terminal.setup_lab.ahead import Rule, check_lookahead, cut_counts
from alpha_terminal.setup_lab.controls import (
    EVENTS,
    FEW_MATCHES,
    RANDOM_DRAWS,
    SPACING,
    TRADES,
    counted_as,
    eligible_returns,
    held_share_and_width,
    kept_matches,
    match_list,
    run_starts,
    sample_dates,
    scaled,
    separate_matches,
)
from alpha_terminal.setup_lab.facts import horizon_facts, lookahead_facts
from alpha_terminal.setup_lab.load import SetupLabError
from alpha_terminal.setup_lab.report import render
from alpha_terminal.text import Reading as SetupLabResult
from alpha_terminal.text import day


def answers(df: pd.DataFrame, rule: Rule) -> np.ndarray:
    mask = np.asarray(rule(df.copy()))
    if mask.shape != (len(df),) or not all(isinstance(v, bool | np.bool_) for v in mask.tolist()):
        raise SetupLabError(
            f"The rule gave {mask.size} answers for {len(df)} bars; "
            "it must give one True or False per bar."
        )
    return mask.astype(bool)


def too_few_bars(symbol: str, count: int, warmup: int, after: int) -> str:
    return (
        f"{symbol} has {count} bars, too few for a warmup of {warmup} "
        f"and {after} bar{'' if after == 1 else 's'} after a match."
    )


def each_horizon(horizons: int | Sequence[int]) -> tuple[int, ...]:
    """The horizons without repeats; one number is one horizon."""
    return tuple(dict.fromkeys([horizons] if isinstance(horizons, Integral) else horizons))


def forward_returns(
    df: pd.DataFrame, warmup: int, horizon: int, pct: float, *, ended: bool = False
) -> tuple[Any, Any]:
    """The positions and returns of every usable bar.

    `ended` is for a market that trades no more: a horizon that passes its last bar exits at its
    last close, so each bar with a next open is usable. The last bar is repeated for that, because
    the carried function then does the same sum on every bar.
    """
    try:
        opened, closed = (df[name].to_numpy(dtype=float) for name in ("open", "close"))
        if ended:
            opened, closed = (np.pad(p, (0, horizon - 1), "edge") for p in (opened, closed))
        return eligible_returns(opened, closed, warmup, horizon, 2 * pct / 100)
    except ValueError:
        raise SetupLabError(
            "The bars hold a missing or zero open price, so returns cannot be worked out."
        ) from None


def part(returns: np.ndarray) -> dict:
    return {"n": len(returns), "mean": float(returns.mean()) if len(returns) else None}


def complete_returns(
    matches: list[int], eligible: tuple[Any, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """The matches that are usable bars, and what each returned."""
    positions, returns = eligible
    complete = np.array([p for p in matches if p in positions], dtype=np.int64)
    return complete, returns[complete - positions[0]] if len(complete) else np.array([])


def generator(seed_text: str) -> np.random.Generator:
    """Random numbers fixed by a text, so the same question always gets the same random dates."""
    return np.random.default_rng(int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:8]))


def split_parts(ts: np.ndarray, matches: np.ndarray, own: np.ndarray) -> dict:
    """The split reading: the last third of the bars' own time, by the entry bar."""
    earlier = ts[matches + 1] < last_third(ts[0], ts[-1])
    return {"earlier": part(own[earlier]), "recent": part(own[~earlier])}


def horizon_figures(
    ts: np.ndarray,
    matches: list[int],
    eligible: tuple[Any, Any],
    horizon: int,
    seed_text: str,
    way: str = EVENTS,
    held: Any = None,
) -> dict:
    """One horizon's figures. `eligible` is the positions and returns of every usable bar.

    `matches` are those kept for this horizon, and `way` says how they were counted. `held` is the
    bars that each complete trade was held, when that is not the horizon for all of them.
    """
    positions, returns = eligible
    complete, own = complete_returns(matches, eligible)
    n = len(complete)
    row = {
        "n": n,
        "too_recent": len(matches) - n,
        "mean": None,
        "median": None,
        "share_gain": None,
        "random_mean": None,
        "diff": None,
        "range": None,
        **split_parts(ts, complete, own),
        "overlap": bool(np.any(np.diff(complete) < horizon)),
        **({"held_share": 0.0} if way == TRADES else {}),
    }
    if not n:
        return row
    rng = generator(seed_text)
    spacing = SPACING
    if way == TRADES:
        spacing = horizon if held is None else int(min(np.diff(complete), default=1))
    picked = sample_dates(positions, n, rng, RANDOM_DRAWS, spacing)
    random_means = returns[picked - positions[0]].mean(axis=1)
    event_means = own[rng.integers(0, n, (RANDOM_DRAWS, n))].mean(axis=1)
    # Less the average of all draws, as `diff` is: one draw's own noise would widen the range.
    low, high = np.percentile(event_means - random_means.mean(), [2.5, 97.5])
    diff = own.mean() - random_means.mean()
    if way == TRADES:
        held = horizon if held is None else held
        row["held_share"], factor = held_share_and_width(eligible, complete, held, horizon)
        diff, low, high = scaled([diff, low, high], diff, factor)
    row.update(
        mean=float(own.mean()),
        median=float(np.median(own)),
        share_gain=float((own > 0).mean()),
        random_mean=float(random_means.mean()),
        diff=float(diff),
        range=None if n < FEW_MATCHES else (float(low), float(high)),
    )
    return row


def match_spans(
    ts: np.ndarray, matches: list[int], horizons: Sequence[int], *, ended: bool = False
) -> list[tuple[int, int]]:
    """Each match as a trade: the next bar to the close of the longest horizon it has in full.

    `ended` is that of `forward_returns`: a horizon that passes the last bar exits there.
    """
    if ended:
        longest = {p: min(max(horizons), len(ts) - 1 - p) for p in matches}
    else:
        longest = {p: max((h for h in horizons if p + h < len(ts)), default=0) for p in matches}
    return [(int(ts[p + 1]), int(ts[p + h])) for p, h in longest.items() if h]


def look_key(df: pd.DataFrame, settings: list) -> str:
    """One identity per look: the same market, bars, matches and settings are the same try."""
    digest = hashlib.sha256(json.dumps(settings).encode())
    digest.update(df["ts"].to_numpy(dtype=np.int64).tobytes())
    digest.update(df["close"].to_numpy(dtype=np.float64).tobytes())
    return digest.hexdigest()


def _readings(data: dict) -> dict:
    """What the text prints, so that a saved idea's page needs no rerun."""
    return {
        "notes": [note for note in (data["bars_note"], *data["notes"]) if note],
        "match_days": data["match_days"],
        "matches": data["separate"],
        "match_runs": data["match_runs"],
        "counted": data["counted"],
        "horizons": data["horizons"],
        **data["fault_counts"],
    }


def record(
    kind: str,
    data: dict,
    variants: int,
    options: dict,
    look_key: str | None,
    source: str | None = None,
    readings: dict | None = None,
    variant_sharpes: Sequence[float] = (),
    result_sha256: str | None = None,
    lookahead: tuple[int, int] | None = None,
    **known: object,
) -> None:
    """Write the ledger row and number the result; a ledger that fails never withholds it.

    `data` gets the number as `run_id` and the earlier run of the same test as `repeat`, which each
    text prints with the number.

    The bars are daily unless `data` names another `timeframe`, and its `bars_note` tells the row
    when they came from a My Data file.
    `source` is the kind itself unless the caller names another. A setup scan, a setup on many
    markets, `after_report`, `big_moves`, `insider_buys`, a setup trade, `when_it_works`,
    `compare_setup`, `event_days`, `take_apart`, `eye_score`, `candle_table`, `correlations`,
    `character`, `character_table`, `two_markets`, `night_day`, `volatility_ahead`, `report_month`
    and `trade_filter` send no `readings`: the page of a saved idea of these kinds shows no figures.
    `variant_sharpes` holds the defined Sharpe a bar of each try, and `result_sha256` names the
    stored result of a call that keeps one.
    `lookahead` is what `cut_counts` gives; a look whose data holds no such check has none. A look
    with the label counts as a try as before: `engine.trials` leaves only its Sharpes out of the
    spread, and it says so. `known` holds the `settings_key` or the `answers` of `write_look`.
    """
    pct, timeframe = data["commission_pct"], data.get("timeframe", "1d")
    row = {
        "source": source or kind,
        "kind": kind,
        "symbol": data["symbol"],
        "timeframe": timeframe,
        "market": market_key(data["symbol"], timeframe),
        "bars_from": data["bars_from"],
        "bars_to": data["bars_to"],
        "bar_count": data["bar_count"],
        "options": {
            "commission_pct": pct,
            "warmup": data["warmup"],
            "seed": data["seed"],
            **options,
        },
        "costs": {"on": pct > 0, "pct": pct, "from": data["commission_from"]},
        "variants": variants,
        "variant_sharpes": list(variant_sharpes),
        "labels": [] if pct > 0 else ["costs-off"],
        "error": None,
        "look_key": look_key,
        "bars_note": data.get("bars_note", ""),
    }
    if lookahead is not None:
        checked, flags = lookahead
        row["labels"] += [SUSPECT] if flags else []
        counts = {"alphaLookaheadChecked": checked, "alphaLookaheadFlags": flags}
        readings = (readings or {}) | counts
    if readings is not None:
        row["readings"] = readings
    if result_sha256 is not None:
        row["result_sha256"] = result_sha256
    # The days of the matches, so that the same setup is known again on newer bars.
    row |= {name: data[name] for name in ("match_dates", "usable_from") if name in data} | known
    data["run_id"], problem, data["repeat"] = write_look(row)
    if problem:
        data["notes"].insert(0, problem)


def read_market(
    df: pd.DataFrame, symbol: str, warmup: int, commission_pct: float | None, seed: int
) -> dict:
    """What a result says of its bars and its cost, before any rule is read."""
    with call("setup_lab") as state:
        pct, source = cost_pct({"commission_pct": commission_pct})
    return {
        "symbol": symbol,
        "bars_from": int(df["ts"].iloc[0]),
        "bars_to": int(df["ts"].iloc[-1]),
        "bar_count": len(df),
        "bars_note": df.attrs.get("note", ""),
        "commission_pct": pct,
        "commission_from": source,
        "warmup": warmup,
        "seed": seed,
        "notes": list(state.notes),
    }


def read_matches(
    df: pd.DataFrame,
    rule: Rule,
    symbol: str,
    warmup: int,
    first: int,
    commission_pct: float | None,
    seed: int,
) -> dict:
    """The matches from bar `first` on, the cost, and what the look-ahead check saw.

    `match_bars` holds the separate matches, or every true bar when the rule is counted as trades:
    each horizon then takes its own `kept_matches`. `match_dates` are their days.
    """
    mask = answers(df, rule)
    true_bars = [int(p) for p in np.flatnonzero(mask) if p >= first]
    way = counted_as(true_bars)
    matches = match_list(true_bars, way)
    days = [day(ts) for ts in df["ts"].iloc[[first, *matches]]]
    return {
        **read_market(df, symbol, warmup, commission_pct, seed),
        "match_days": len(true_bars),
        "match_runs": len(run_starts(true_bars)),
        "counted": way,
        "separate": len(separate_matches(true_bars)),
        "match_bars": matches,
        "usable_from": days[0],
        "match_dates": days[1:],
        "lookahead": check_lookahead(df, rule, mask, matches),
    }


def read_horizons(
    df: pd.DataFrame,
    rule: Rule,
    *,
    symbol: str,
    warmup: int,
    commission_pct: float | None,
    horizons: Sequence[int],
    seed: int,
) -> dict:
    """The whole study of one rule, before it is recorded: `setup_lab` and `event_days` share it."""
    data = read_matches(df, rule, symbol, warmup, warmup, commission_pct, seed)
    ts, way = df["ts"].to_numpy(dtype=np.int64), data["counted"]
    kept = {h: kept_matches(data["match_bars"], way, h) for h in horizons}
    eligible = {h: forward_returns(df, warmup, h, data["commission_pct"]) for h in horizons}
    data["horizons"] = {
        h: horizon_figures(ts, kept[h], eligible[h], h, f"{symbol}|{h}|{seed}", way)
        for h in horizons
    }
    spans = [span for h in horizons for span in match_spans(ts, kept[h], [h])]
    data["fault_counts"], flagged = data_flags(df, spans)
    data["notes"] += [*flagged, *horizon_facts(data), *lookahead_facts(data["lookahead"])]
    if sentence := dividend_note(symbol, df) or contract_note(symbol, df):
        data["notes"].append(sentence)
    return data


def setup_lab(
    df: pd.DataFrame,
    rule: Rule,
    *,
    symbol: str,
    warmup: int = 0,
    commission_pct: float | None = None,
    horizons: int | Sequence[int] = (1, 3, 5, 10, 20),
    seed: int = 7,
) -> SetupLabResult:
    """Returns after the bars where `rule` is True, beside random dates on the same market.

    `df` is the frame of `load_bars`; `rule(df)` gives one True or False per bar from data up to
    that bar's close. `warmup` is the longest window the rule uses. With no bar after the warm-up
    the answer is one sentence, and its data holds no horizon.
    """
    horizons = each_horizon(horizons)
    if warmup < 0 or any(h < 1 for h in horizons):
        raise SetupLabError("warmup must be 0 or more and every horizon 1 or more.")
    if len(df) <= warmup:
        # No bar was looked at, so there is no try to record.
        return SetupLabResult(
            text=too_few_bars(symbol, len(df), warmup, min(horizons, default=1)),
            data={"symbol": symbol, "match_bars": [], "horizons": {}, "run_id": 0},
        )
    data = read_horizons(
        df,
        rule,
        symbol=symbol,
        warmup=warmup,
        commission_pct=commission_pct,
        horizons=horizons,
        seed=seed,
    )
    matches = data["match_bars"]
    key = look_key(df, [symbol, matches, list(horizons), data["commission_pct"], warmup, seed])
    options = {"horizons": list(horizons)}
    seen, kept = cut_counts(data["lookahead"]), _readings(data)
    record("setup_lab", data, len(horizons), options, key, readings=kept, lookahead=seen)
    return SetupLabResult(text=render(data), data=data)
