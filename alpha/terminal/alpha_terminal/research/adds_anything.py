"""Does a new ranking say anything that my old one does not?

    from alpha_terminal.research.adds_anything import adds_anything
    print(adds_anything(new, old, name="20 days up", old_name="120 days up"))

Why it is built this way: a new ranking that is nearly the old one looks just as good in a panel
test of its own, and then seems to be a second reason. So the answer in the first line is read from
what is left of the new ranking when the old one is taken out (`two_factors.leftover`), and never
from the new one alone. All four rankings use the same markets on the same days, or a difference
between two rows could come from the markets and not from the ranking. The run, the look-ahead check
and the ledger row are those of `panel_test`. The old ranking, the new one and both averaged are
tries, because a person can keep any of them; the leftover is not something to hold and is none.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable

import numpy as np
import pandas as pd

from alpha_terminal.engine import trials
from alpha_terminal.engine.data_flags import fault_lines, panel_faults
from alpha_terminal.engine.looks import write_look
from alpha_terminal.engine.marks import ranking_answers
from alpha_terminal.engine.montecarlo import mean_block
from alpha_terminal.markets.bars import DAY_DEFINITION
from alpha_terminal.reports.words import NOT_DEFINED
from alpha_terminal.research import panel_stats, two_factors
from alpha_terminal.research.panel_report import (
    NO_FILLS,
    WIDE,
    class_sentences,
    counted_line,
    list_sentences,
)
from alpha_terminal.research.panel_rows import ledger_rows
from alpha_terminal.research.panel_test import (
    COMMISSION_PCT,
    PanelTestError,
    blank_row,
    call_facts,
    check_arguments,
    check_lookahead,
    first_run,
    read_panel,
    values_key,
)
from alpha_terminal.text import Reading, cut, table
from alpha_validation.bootstrap import stationary_bootstrap_indices

KIND = "adds_anything"
DRAWS = 2000
OLD, NEW, BOTH, REST = "Old alone", "New alone", "Both averaged", "New without old"
_HEAD = ("", "rank corr", "earlier", "recent", "top/year", "top-all/year", "replaced", "periods")
# Characters, so that the whole text stays short enough to quote.
_MOST_NAME = 60
_MOST_ERROR = 300


def adds_anything(
    new: Callable | pd.DataFrame,
    old: Callable | pd.DataFrame,
    *,
    name: str,
    old_name: str,
    horizon: int = 5,
    asset_class: str = "stock",
    panel: object = None,
    new_source: str | None = None,
    old_source: str | None = None,
) -> Reading:
    """What the ranking `new` says beyond the ranking `old`; print the answer.

    Both are factor functions as in `panel_test`: they get the panel and return a frame, days down
    and symbols across, a higher value for "expected to do better". The sources are their code as
    text.
    """
    if not all(isinstance(given, str) and given for given in (name, old_name)):
        raise PanelTestError(
            'Give both rankings a name: adds_anything(new, old, name="...", old_name="...").'
        )
    check_arguments(new, name, horizon, None)
    if panel is None:
        panel = read_panel(asset_class)
    facts = [
        call_facts(panel, factor, called, horizon, asset_class, source)
        for factor, called, source in ((new, name, new_source), (old, old_name, old_source))
    ]
    call = _both_facts(*facts)
    whose = [
        f'The new ranking "{cut(name, _MOST_NAME)}": ',
        f'The old ranking "{cut(old_name, _MOST_NAME)}": ',
    ]
    factors = list(zip((new, old), whose, strict=True))
    runs = [first_run(factor, panel, blank_row(call), said) for factor, said in factors]
    values = [made for made, _ in runs]
    found = _read(*values, panel, call)
    # After the reading: its redraws keep the key of the code, so equal figures get equal ranges.
    call["look_key"] = values_key(call["look_key"], *values)
    call["answers"] = ranking_answers(*values)
    for fact, made in zip(facts, values, strict=True):
        fact["look_key"] = values_key(fact["look_key"], made)

    notes, flags = [], 0
    for (factor, said), (made, seconds) in zip(factors, runs, strict=True):
        looked, sentences = check_lookahead(factor, panel, made, seconds, None)
        flags += looked["flags"]
        notes += [said + sentence for sentence in sentences]

    faults = panel_faults(panel.close)
    notes += fault_lines(faults, call["markets"], with_names=asset_class != WIDE)

    same = facts[0]["look_key"] == facts[1]["look_key"]
    run_id, so_far, lost = _record(call, facts, found["tables"], flags, same)
    if lost:
        notes.insert(0, cut(lost, _MOST_ERROR))
    found |= {"runId": run_id, "tries": so_far, "variants": call["variants"], "flags": flags}
    found["faults"] = faults
    return Reading(_text(call, found, notes), found)


def _both_facts(new: dict, old: dict) -> dict:
    """The facts of this call: those of the panel, with the names and the code of both rankings."""
    scripts = f"{new['script_hash']}+{old['script_hash']}"
    look = json.loads(new["look_key"])
    return {
        **new,
        "kind": KIND,
        "old_name": old["name"],
        "script_hash": hashlib.sha256(scripts.encode()).hexdigest(),
        "look_key": trials.look_key(scripts, look["data"], look["options"]),
    }


def _read(new: pd.DataFrame, old: pd.DataFrame, panel: object, call: dict) -> dict:
    """The four rankings on the same markets and days, and what is read from them."""
    horizon, per_year = call["horizon"], call["bars_per_year"] / call["horizon"]
    fwd = panel_stats.forward_returns(
        panel.open, horizon, panel.close if call["asset_class"] == WIDE else None
    )
    first, second = two_factors.shared(new, old)
    rows = panel_stats.rebalance_rows(second, horizon)
    rankings = {
        OLD: second,
        NEW: first,
        # Rounded, or what a sum leaves behind the 12th digit would order markets that are equal.
        BOTH: two_factors.average_rank(new, old).round(12),
        REST: two_factors.leftover(new, old),
    }
    nets, tables, split = {}, {}, None
    for which, ranking in rankings.items():
        periods, _ = panel_stats.period_table(ranking, fwd, rows)
        nets[which] = panel_stats.with_costs(periods, COMMISSION_PCT)
        earlier, recent, cut_day = panel_stats.split_tables(nets[which])
        tables[which] = {
            **panel_stats.summarise(nets[which], per_year),
            "earlier": _mean_ic(earlier),
            "recent": _mean_ic(recent),
        }
        split = cut_day if which == OLD else split
    # A ranking that is one value on all days has no correlation; rounding would make one up.
    varies = tables[OLD]["ic_days"] and tables[NEW]["ic_days"]
    change = (nets[BOTH]["top_net"] - nets[OLD]["top_net"]).dropna() * per_year * 100
    return {
        "tables": tables,
        "split": "" if split is None else f"{split:%Y-%m-%d}",
        "beyond": _mean_range(nets[REST]["ic"].dropna(), call["look_key"]),
        "change": _mean_range(change, call["look_key"]),
        "alike": two_factors.alike(new, old) if varies else float("nan"),
        "grid": (two_factors.grid(new, old, fwd, rows) * 100).tolist(),
    }


def _mean_ic(periods: pd.DataFrame) -> float | None:
    """None and not 0 when no period has a correlation: a 0 would read as a measured figure."""
    found = periods["ic"].dropna()
    return float(found.mean()) if len(found) else None


def _mean_range(values: pd.Series, key: str) -> dict:
    """The mean and its 95% range from redraws in blocks; the same key gives the same redraws."""
    n = len(values)
    if n < 2:
        return {"n": n, "mean": None, "low": None, "high": None}
    seed = int.from_bytes(hashlib.sha256(f"adds-anything:{key}".encode()).digest()[:8])
    rows = stationary_bootstrap_indices(
        n, mean_block=mean_block(n), n_resamples=DRAWS, rng=np.random.default_rng(seed)
    )
    low, high = np.percentile(values.to_numpy()[rows].mean(axis=1), [2.5, 97.5])
    return {"n": n, "mean": float(values.mean()), "low": float(low), "high": float(high)}


def _record(
    call: dict, facts: list[dict], tables: dict, flags: int, same: bool
) -> tuple[int, int, str]:
    """Write the one row: its number, the tries so far, and a sentence when it was not written.

    A ranking whose own panel test is in the ledger was counted there; an error row counted
    nothing. One ranking given twice (`same`: the two look keys are equal) is one try.
    """
    rows, market = ledger_rows(), call["market"]
    held = {
        row.get("look_key")
        for row in rows
        if row.get("market") == market and "error" not in row.get("labels", [])
    }
    counted = [BOTH]
    for which, fact in zip((NEW, OLD), facts, strict=True):
        if fact["look_key"] not in held and not (same and which == OLD):
            counted.append(which)
    call["variants"] = len(counted)
    so_far = len(counted) + trials.earlier_looks(rows, market, call["look_key"])[0]
    # Less all markets, as in a panel test: the rise of every market is no skill.
    sharpes = [tables[which]["spread_sharpe"] for which in counted]
    row = blank_row(call)
    row |= {
        "options": {**row["options"], "old_name": call["old_name"]},
        "variants": len(counted),
        "variant_sharpes": [sharpe for sharpe in sharpes if sharpe is not None],
        "readings": {"alphaTrialCount": so_far, "alphaLookaheadFlags": flags},
        "labels": [trials.SUSPECT] if flags else [],
    }
    run_id, lost, call["repeat"] = write_look(row)
    return run_id, so_far, lost


def _num(value: float | None, digits: int, unit: str = "") -> str:
    """A rounded number; adding 0.0 takes the minus from a rounded zero."""
    return NOT_DEFINED if value is None else f"{round(value, digits) + 0.0:.{digits}f}{unit}"


def _answer(found: dict) -> str:
    beyond, tables, alike = found["beyond"], found["tables"], found["alike"]
    if tables[OLD]["periods"] and not tables[REST]["periods"]:
        if np.isnan(alike):
            return "The two rankings cannot be compared: one of them does not vary across markets."
        turned = ", turned round" if alike < 0 else ""
        return (
            f"The new ranking orders the markets as the old one does{turned}. "
            "Nothing is left to test."
        )
    if beyond["mean"] is None:
        return (
            "What the new ranking says beyond the old one cannot be read: that needs 2 periods "
            f"with a rank correlation, on days when {panel_stats.MIN_MARKETS} markets have both "
            f"values and a return. There are {beyond['n']}."
        )
    said = (
        "What the new ranking says beyond the old one: rank correlation "
        f"{_num(beyond['mean'], 3)} on average, 95% range {_num(beyond['low'], 3)} to "
        f"{_num(beyond['high'], 3)}."
    )
    if beyond["low"] <= 0 <= beyond["high"]:
        said += " This cannot be told apart from nothing."
    return said


def _cells(which: str, figures: dict) -> tuple[str, ...]:
    if not figures["periods"]:
        return (which, *["-"] * (len(_HEAD) - 2), "0")
    return (
        which,
        _num(figures["ic_mean"] if figures["ic_days"] else None, 3),
        *(_num(figures[key], 3) for key in ("earlier", "recent")),
        *(_num(figures[key], 1, "%") for key in ("top_year", "spread_year")),
        f"{figures['turnover']:.0%}",
        str(figures["periods"]),
    )


def _flat_lines(tables: dict) -> list[str]:
    """Two opposite rankings average to one rank for all: a row that must not be read as a rule."""
    return [
        f"{which}: all markets have the same rank, so its top third is only the order of the list."
        for which, figures in tables.items()
        if figures["periods"] and not figures["ic_days"]
    ]


def _change_line(change: dict) -> str:
    if change["mean"] is None:
        return "What both averaged would change is not computed: that needs at least 2 periods."
    mean, low, high = (_num(change[key], 1, "%") for key in ("mean", "low", "high"))
    return (
        "What it would change: top third after costs of both averaged less that of the old one "
        f"alone, {mean} a year, 95% range {low} to {high} "
        "(mean difference a period times the periods in a year, not compounded)."
    )


def _grid_lines(cells: list[list[float]]) -> list[str]:
    if np.isnan(cells).any():
        return [
            "The nine groups are left out: no used day had "
            f"{two_factors.MIN_IN_GRID} markets with both values and a return."
        ]
    thirds = ("low", "middle", "high")
    lines = [
        (f"old {third}", *(_num(cell, 2, "%") for cell in line))
        for third, line in zip(thirds, cells, strict=True)
    ]
    return [
        "Mean next return before costs, by old third and by new third inside it:",
        table([("", *(f"new {third}" for third in thirds)), *lines]),
        "Read along a line: does the new ranking still sort markets that the old one ranks alike?",
    ]


def _text(call: dict, found: dict, notes: list[str]) -> str:
    alike = found["alike"]
    recent = f" The recent part starts on {found['split']}." if found["split"] else ""
    return "\n".join(
        [
            _answer(found),
            f"New: {cut(call['name'], _MOST_NAME)}. Old: {cut(call['old_name'], _MOST_NAME)}. "
            f"{call['markets']} {call['asset_class']} markets, {call['days']} UTC days "
            f"({call['first']} to {call['last']}).",
            *notes,
            "Rule: rank at the close of day t, buy at the next open, sell at the open "
            f"{call['horizon']} days later; periods do not overlap. Only markets with both values "
            f"on the day. The figures a year are after a commission of {COMMISSION_PCT:.2f}% a "
            f"side; all markets are uncharged.{recent}",
            table([_HEAD, *(_cells(*item) for item in found["tables"].items())]),
            *_flat_lines(found["tables"]),
            _change_line(found["change"]),
            "How alike: the middle daily rank correlation of the two is "
            f"{_num(None if np.isnan(alike) else alike, 2)}.",
            *_grid_lines(found["grid"]),
            " ".join([*class_sentences(call), *list_sentences(call), DAY_DEFINITION]),
            f"{NO_FILLS} {counted_line(call, found['runId'], found['tries'])}",
        ]
    )
