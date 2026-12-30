"""How many tries a result is part of, and its Sharpe read against that many tries.

One good-looking backtest after twenty tries on the same market is luck more often than not, and the
ledger holds every look. A result therefore counts its own variants plus every earlier look at its
market, and reads its Sharpe against the best Sharpe that many no-skill tries would show (Bailey and
López de Prado, from the carried `alpha_validation.dsr`). The count has no grouping of scripts into
idea families, and each identical script, data and options combination counts once: running the same
look again is not a new try, and neither is sending an option's default in words. A script that was
written anew is known by its stored result: the same result at the same commission on the same bars
is no new try, when it holds at least `LEAST_MATCHES` trades. A stored walk-forward result is that
of its best variant alone, so there the Sharpes of all its variants must be the same too; another
grid with the same best is new tries. A ranking of many markets is known by its values in place of
its script (`panel_test.values_key`). Every counted try is in the deflated Sharpe, also one that has
no Sharpe of its own (a Setup Lab look, a failed variant): the spread comes from the Sharpes there
are, and the number of tries is the number shown.

A look the engine labelled look-ahead suspected still counts as a try, but its Sharpe does not
set the spread of tries: a Sharpe that reads future bars is not a no-skill try.

That spread is the published formula, and it is right when the tries have no skill. Tries that win
and lose for a reason differ far more than luck makes them, and the bar is then too high for a true
edge. So a second chance is read against tries that differ by the error of a Sharpe alone, and a
note says when the spread is wider than that. The first number keeps its formula.

The edge hunt writes rows of the kind `hunt`, and the search of single markets rows of the kind
`market_search`: many machine-made ideas on many markets in one row. They are tries at each daily
market that was read, so the count and the deflated Sharpe hold them. The owner's own count and
number stand beside those, because a machine's hundreds of ideas would otherwise hide what the
owner's few tries say.

These are readings. Nothing here refuses or withholds a result, and the carried code's yes-or-no
field is never read: only its numbers are.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping, Sequence

import numpy as np
from scipy.stats import chi2

from alpha_core import DataError
from alpha_terminal.engine.costs import DEFAULT_COMMISSION_PCT
from alpha_terminal.engine.ledger import _plain, market_key
from alpha_terminal.engine.state import note
from alpha_terminal.text import chance, day
from alpha_validation.dsr import expected_max_sharpe, probabilistic_sharpe_ratio

SUSPECT = "lookahead-suspected"
HUNT, SEARCH = "hunt", "market_search"
MANY_RULES = (HUNT, SEARCH)  # these rows hold the tries of a machine, on all their `symbols`
LEAST_MATCHES = 3  # with fewer equal matches or trades two different rules look the same too often
TESTED_BEFORE = "The same script, settings and market were tested before: "
SAME_TRADES_BEFORE = "A test with the same trades and settings was made before: "
TRIAL_NOTE = "lower bound: only the tests recorded in this terminal are counted"
WIDER_THAN_LUCK = "Your tries on this market differ more than luck alone makes them"
# The options that change the strategy's returns. Monte Carlo draws, folds and the like do not.
LOOK_OPTIONS = ("from", "to", "params", "commission_pct", "capital")
OPTION_DEFAULTS = {"capital": 100_000, "commission_pct": DEFAULT_COMMISSION_PCT}


def look_key(script_hash: str, data_hashes: Sequence[str], options: Mapping) -> str:
    """One identity per look: the same script, data and options are the same try."""
    shown = {k: options.get(k) for k in LOOK_OPTIONS if options.get(k) is not None}
    if "capital" not in shown and options.get("initial_capital") is not None:
        shown["capital"] = options["initial_capital"]  # their engine's other name for it
    # `default=str`: an option JSON cannot hold (a date) is still a stable identity by its text.
    return json.dumps(
        {"script": script_hash, "data": list(data_hashes), "options": shown},
        sort_keys=True,
        default=str,
    )


def _is_default(name: str, value: object) -> bool:
    try:
        return name in OPTION_DEFAULTS and float(value) == OPTION_DEFAULTS[name]
    except (TypeError, ValueError):
        return False


def _compared(key: str | None) -> str | None:
    """The key as it is compared: without the options that equal their default.

    Done here and not in `look_key`, so that the keys already in the ledger, which is never
    rewritten, compare the same way as new ones. Setup Lab's key is a hash: it stays as it is.
    """
    try:
        look = json.loads(key)
    except (TypeError, ValueError):
        return key
    if not isinstance(look, dict) or not isinstance(look.get("options"), dict):
        return key
    look["options"] = {k: v for k, v in look["options"].items() if not _is_default(k, v)}
    return json.dumps(look, sort_keys=True)


def _compared_market(market: str | None) -> str:
    """The market as it is compared: older rows can still be named SPY_LONG."""
    symbol, _, timeframe = (market or "").partition("|")
    return market_key(symbol, timeframe)


def own_rows(rows: list[dict]) -> list[dict]:
    """The rows of the owner's own tests, without those of the hunt and of a search of markets."""
    return [row for row in rows if row.get("kind") not in MANY_RULES]


def is_at_market(row: Mapping, market: str) -> bool:
    """Whether the row is a look at this market; a hunt and a search read all their `symbols`."""
    market = _compared_market(market)
    if _compared_market(row.get("market")) == market:
        return True
    if row.get("kind") not in MANY_RULES:
        return False
    return any(market_key(symbol, "1d") == market for symbol in row.get("symbols") or [])


def _enough_trades(row: Mapping) -> bool:
    """Whether the row says that its result holds enough trades to be known by them; an older row
    of a Monte Carlo or a walk-forward does not say it."""
    trades = row.get("trade_count") or (row.get("readings") or {}).get("totalTrades")
    return (trades or 0) >= LEAST_MATCHES


def _result_key(row: Mapping) -> tuple:
    """What two looks with the same outcome share, whatever the text of their scripts.

    The bars are part of it, because new bars are a new look: a stored result ends where the account
    is gone, so more bars after that day leave it the same.
    """
    pct = (row.get("costs") or {}).get("pct")
    sharpes = tuple(row.get("variant_sharpes") or ())
    bars = row.get("bars_from"), row.get("bars_to")
    return row.get("result_sha256"), pct, bars, row.get("variants"), sharpes


def earlier_looks(
    rows: list[dict], market: str, own_key: str, own: Mapping | None = None
) -> tuple[int, list[float], int]:
    """The earlier looks at this market: all their tries, the Sharpes of the clean ones, and the
    tries of the looks labelled look-ahead suspected (counted in the first, left out of the second).

    `own` is the ledger row of the look itself, as far as it is known: an earlier look with the same
    result on the same bars is the same try.
    """
    seen: set[str | None] = set()
    results = {_result_key(own)} if own else set()
    # Equal results hold equally many trades, so one row that says how many speaks for all.
    known = {row.get("result_sha256") for row in (*rows, own or {}) if _enough_trades(row)}
    variants = suspect = 0
    sharpes: list[float] = []
    own_key = _compared(own_key)
    for row in rows:
        if not is_at_market(row, market) or "error" in row.get("labels", []):
            continue
        key = _compared(row.get("look_key"))
        if key == own_key or key in seen:
            continue
        seen.add(key)
        if row.get("result_sha256") and row["result_sha256"] in known:
            if (result := _result_key(row)) in results:
                continue
            results.add(result)
        variants += row.get("variants", 0)
        if SUSPECT in row.get("labels", []):
            suspect += row.get("variants", 0)
        else:
            sharpes.extend(row.get("variant_sharpes", []))
    return variants, sharpes, suspect


def same_result(rows: Sequence[Mapping], own: Mapping) -> int:
    """The newest earlier run with the result of `own` on the same bars, as `earlier_looks` counts
    it: `own` adds no try to it. 0 for none."""
    if not own.get("result_sha256") or not _enough_trades(own):
        return 0
    wanted, market = _result_key(own), own["market"]
    alike = (row for row in reversed(rows) if is_at_market(row, market) and not is_error(row))
    return next((row["run_index"] for row in alike if _result_key(row) == wanted), 0)


def is_error(row: Mapping) -> bool:
    return bool(row.get("error")) or "error" in (row.get("labels") or [])


def _settings(row: Mapping) -> tuple:
    """What two equal tests share beside the script: an option that was typed equals the same
    default. The commission is that of `costs`, because the default itself can be another one. The
    markets of a portfolio test are the same in any order.
    """
    options = _plain(row.get("options") or {})
    kept = {k: v for k, v in options.items() if k != "commission_pct" and not _is_default(k, v)}
    if kept.get("symbols"):  # a ranking of a whole group holds none
        kept["symbols"] = sorted(kept["symbols"])
    return row.get("kind"), row.get("market"), (row.get("costs") or {}).get("pct"), kept


def same_settings(rows: Sequence[Mapping], own: Mapping) -> Iterator[Mapping]:
    """The earlier runs of the kind, market, commission and options of `own`, the newest first."""
    wanted = _settings(own)
    return (row for row in reversed(rows) if not is_error(row) and _settings(row) == wanted)


def run_words(row: Mapping) -> str:
    """The run, its day and its last bar, as a sentence names an earlier test."""
    last = f", on bars to {day(row['bars_to'])}" if row.get("bars_to") is not None else ""
    return f"run {row['run_index']} on {str(row.get('recorded_at'))[:10]}{last}"


def repeated_run(rows: Sequence[Mapping], own: Mapping) -> tuple[int, str]:
    """The newest earlier run of the same script and settings and the sentence that names it; 0 and
    "" for none. `own` is the ledger row that is about to be written, as far as it is known.
    """
    for row in same_settings(rows, own):
        if row.get("script_hash") == own["script_hash"]:
            return row["run_index"], f"{TESTED_BEFORE}{run_words(row)}."
    return 0, ""


def _suspect_note(n: int) -> str:
    if n == 1:
        return (
            "1 earlier try at this market is labelled look-ahead suspected. "
            "It counts as a try; its Sharpe is left out of the spread of tries."
        )
    return (
        f"{n} earlier tries at this market are labelled look-ahead suspected. "
        "They count as tries; their Sharpes are left out of the spread of tries."
    )


def searched_by(rows: Sequence[Mapping], markets: Sequence[str]) -> str:
    """Who made the tries at these markets that are not the owner's own."""
    kinds = {
        row.get("kind")
        for row in rows
        if row.get("kind") in MANY_RULES and any(is_at_market(row, market) for market in markets)
    }
    return "ALPHA's own searches" if SEARCH in kinds else "the edge hunt"


def _hunt_note(
    market: str, who: str, own: tuple[int, float | None], every: tuple[int, float | None]
) -> str:
    symbol = _compared_market(market).partition("|")[0]
    group = "this group" if symbol.startswith("PANEL:") else f"a group that holds {symbol}"
    ideas = every[0] - own[0]
    own_luck, luck = ("not defined" if n is None else f"{n:.2f}" for _, n in (own, every))
    return (
        f"Against your own {own[0]} {'try' if own[0] == 1 else 'tries'} the luck number is "
        f"{own_luck}. {who[0].upper()}{who[1:]} also tried {ideas} "
        f"{'idea' if ideas == 1 else 'ideas'} on {group}; against all {every[0]} it is {luck}."
    )


def _read_against_tries(
    returns: np.ndarray, clean: list[float], tries: int, whose: str
) -> tuple[float, float, float] | tuple[None, None, None]:
    """The readings against the best of all `tries`, whose spread is that of the clean Sharpes.

    All three are None, with a note, when the returns have no Sharpe to read.
    """
    sharpes = np.asarray(clean, dtype=float)
    # Equal Sharpes are found by their range: rounding of the mean can leave their variance above 0.
    spread_known = len(sharpes) >= 2 and np.ptp(sharpes) > 0
    variance = float(np.var(sharpes, ddof=1)) if spread_known else 0.0
    if tries > 1 and not spread_known:
        note(
            f"{whose} {tries} tries at this market could not be used in the deflated Sharpe, "
            "because their spread is not known."
        )
    try:
        expected_max = expected_max_sharpe(variance, tries)
        deflated = probabilistic_sharpe_ratio(returns, benchmark_sr=expected_max)
        found = deflated, probabilistic_sharpe_ratio(returns), expected_max
        if not all(math.isfinite(v) for v in found):
            # Returns equal but for rounding make the carried moments nan without raising.
            raise DataError("the returns are too nearly equal to measure their shape")
    except DataError as error:
        note(f"Deflated Sharpe is not defined for this run ({error}); it is shown as not defined.")
        return None, None, None
    return found


def _read_against_luck_alone(returns: np.ndarray, clean: list[float], tries: int) -> float:
    """The chance against the best of `tries` that differ by the error of a Sharpe alone.

    A note says when the clean Sharpes differ more than that: less than 1 time in 100 by luck.
    """
    steps, others = len(returns) - 1, len(clean) - 1
    found = probabilistic_sharpe_ratio(returns, benchmark_sr=expected_max_sharpe(1 / steps, tries))
    if others > 0 and others * np.var(clean, ddof=1) * steps > chi2.ppf(0.99, others):
        note(
            f"{WIDER_THAN_LUCK}, so the deflated Sharpe is too strict here. Against the best of "
            f"{tries} tries that differ by luck alone, the chance is {chance(found)}."
        )
    return found


def trial_readings(
    returns: np.ndarray,
    own_sharpes: list[float],
    variants: int,
    rows: list[dict],
    market: str,
    own_key: str,
    own: Mapping | None = None,
) -> dict:
    earlier, sharpes, suspect = earlier_looks(rows, market, own_key, own)
    if suspect:
        note(_suspect_note(suspect))
    tries = variants + earlier
    clean = sharpes + own_sharpes
    deflated, probable, expected_max = _read_against_tries(returns, clean, tries, "The")
    defined = deflated is not None
    luck_only = _read_against_luck_alone(returns, clean, tries) if defined else None
    own_earlier, sharpes, _ = earlier_looks(own_rows(rows), market, own_key, own)
    own_tries, own_deflated = variants + own_earlier, deflated
    if own_tries != tries:
        own_deflated = _read_against_tries(returns, sharpes + own_sharpes, own_tries, "Your own")[0]
        who = searched_by(rows, [market])
        note(_hunt_note(market, who, (own_tries, own_deflated), (tries, deflated)))
    return {
        "alphaOwnTrialCount": own_tries,
        "alphaOwnDeflatedSharpe": own_deflated,
        "alphaTrialCount": tries,
        "alphaTrialCountNote": TRIAL_NOTE,
        "alphaEarlierLooks": earlier,
        "alphaDeflatedSharpe": deflated,
        "alphaDeflatedLuckOnly": luck_only,
        "alphaProbSharpePositive": probable,
        "alphaExpectedMaxSharpe": expected_max,  # per bar, not annualised
    }
