"""Does a learning bot beat holding, equal weight and a simple trend rule? Read once, five times.

A prompt that leads here: "Does a learning bot beat the simple rule?"

    from alpha_terminal.bot_test import bot_test
    print(bot_test())

Why it is built this way: five bots learn on the same early years and differ only in their seed, so
how far they lie apart is the luck of the draw, and all of them are shown. The lab answers with
weights only. The money of the bots and of the three simple plans is worked out here by one market
(`workers/lab/bot_market.py`), so days, fills and costs are the same for all of them. The bot that
is compared is the middle one by return, because the best of five would be chosen by its result.
"""

from __future__ import annotations

import importlib.util
import math
from types import ModuleType

import numpy as np
import pandas as pd

from alpha_terminal.engine.costs import cost_note, cost_pct
from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.engine.repeats import settings_key
from alpha_terminal.engine.split import last_third
from alpha_terminal.engine.state import call
from alpha_terminal.lab import LAB_FOLDER, LabError, install_command, run_lab
from alpha_terminal.local_data import LocalDataError
from alpha_terminal.long_history import load_long
from alpha_terminal.luck.figures import year_figures
from alpha_terminal.rank_markets.reading import Series, figures
from alpha_terminal.reports.words import NOT_DEFINED
from alpha_terminal.research.reading import ResearchError, look_key, record
from alpha_terminal.text import Reading, table

KIND, MARKET = "bot_test", "FUNDS8"
FUNDS = ("SPY", "EFA", "EEM", "IEF", "TLT", "LQD", "GLD", "USO")
LEARN_UNTIL = pd.Timestamp("2015-12-31")
EVERY, PER_YEAR = 5, 50.4  # trading days in a step, steps in a year
SEEDS = (0, 1, 2, 3, 4)
SECONDS, TIMEOUT = 420, 540  # the assistant's run_python stops at 600
LEAST_STEPS = 4  # with fewer the range of a mean cannot be worked out
HELD, EQUAL, TREND = "SPY held", "Equal weight", "Trend rule"
LUCK = "The same method, the same data, another start: this is luck of the draw."
READ_ONCE = "Read once: a second look with other settings uses these years up."
LIMITS = (
    "Eight funds that are still traded today. Dividends are left out, which is hard on the bond "
    "funds. Cash earns nothing here. The worst fall is read at the openings every fifth day; "
    "inside the week it was deeper."
)


def _market_module() -> ModuleType:
    """The lab's own market. It needs numpy only, so it loads here, also without the lab."""
    spec = importlib.util.spec_from_file_location("bot_market", LAB_FOLDER / "bot_market.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _prices() -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """The days that all eight funds have, with their opens and closes as (days, funds)."""
    bars = {name: load_long(name).set_index("ts")[["open", "close"]] for name in FUNDS}
    joined = pd.concat(bars, axis=1, join="inner").dropna()
    opened, close = (
        joined.xs(name, axis=1, level=1).to_numpy(dtype=np.float64) for name in ("open", "close")
    )
    return pd.to_datetime(joined.index, unit="s"), opened, close


def _ask(market: object, learn: np.ndarray, read: np.ndarray) -> tuple[dict, dict]:
    """The weights of each seed that ran, and why the others did not."""
    payload = {
        "opened": market.opened,
        "close": market.close,
        "learn": learn,
        "read": read,
        "cost": market.cost,
        "every": EVERY,
        "seeds": list(SEEDS),
        "seconds": SECONDS,
    }
    runs = run_lab("bot_test", payload, TIMEOUT)["runs"]
    ran = {run["seed"]: run["weights"] for run in runs if "weights" in run}
    missing = {run["seed"]: run["missing"] for run in runs if "missing" in run}
    if not ran:
        # The first seed always has time, so with none at all the lab lacks a package.
        why = next(iter(missing.values()))
        raise LabError(f"No bot was run: {why}. Install the lab with: {install_command()}")
    return ran, missing


def _simple_plans(close: np.ndarray, read: np.ndarray, year: int) -> dict[str, np.ndarray]:
    """The weights, cash last, of the three plans that need no learning."""
    count = len(FUNDS)
    held = np.zeros((len(read), count))
    held[:, FUNDS.index("SPY")] = 1.0
    plans = {
        HELD: held,
        EQUAL: np.full((len(read), count), 1 / count),
        TREND: (close[read] > close[read - year]) / count,
    }
    return {name: np.c_[w, 1 - w.sum(axis=1)] for name, w in plans.items()}


def _row(growth: np.ndarray, turnover: np.ndarray) -> dict:
    year, sharpe = year_figures(growth - 1, PER_YEAR)
    worth = np.cumprod(np.r_[1.0, growth])
    return {
        "year_pct": year,
        "sharpe": sharpe,
        "worst_fall_pct": float((1 - worth / np.maximum.accumulate(worth)).max()) * 100,
        "turnover": float(turnover.mean()) * PER_YEAR,
    }


def _bot(seed: int) -> str:
    return f"Bot, seed {seed}"


def _compared(data: dict, days: pd.DatetimeIndex) -> dict:
    """The middle seed by return a year, less two simple plans, in points a year."""
    seeds = sorted(data["ran"], key=lambda seed: data["rows"][_bot(seed)]["year_pct"])
    middle = seeds[(len(seeds) - 1) // 2]
    own, weights = data["returns"][_bot(middle)], data["weights"]
    recent = np.asarray(days >= last_third(days[0], days[-1]))
    others = {"equal weight": EQUAL, "the trend rule": TREND}
    series = {
        words: Series((own - data["returns"][name]) * PER_YEAR * 100, recent)
        for words, name in others.items()
    }
    apart = np.abs(weights[_bot(middle)] - weights[EQUAL])[:, :-1].sum(axis=1) / 2
    return {
        "worst_seed": seeds[0],
        "middle": middle,
        "best_seed": seeds[-1],
        "less": figures(series, 1),
        "distance_pct": float(apart.mean()) * 100,
    }


def _earlier_looks() -> int:
    try:
        return sum(row.get("kind") == KIND for row in read_rows())
    except LedgerError:
        return 0  # the write that follows says what is wrong


def _record(data: dict, days: pd.DatetimeIndex, close: np.ndarray) -> str:
    pct, ts = data["commission_pct"], days.as_unit("s").asi8
    options = {
        "funds": list(FUNDS),
        "learn_until": f"{LEARN_UNTIL:%Y-%m-%d}",
        "every": EVERY,
        "seeds": data["ran"],
        "commission_pct": pct,
    }
    bars = pd.DataFrame({"ts": np.repeat(ts, len(FUNDS)), "close": close.ravel()})
    sharpes = [data["rows"][_bot(seed)]["sharpe"] for seed in data["ran"]]
    return record(
        KIND,
        MARKET,
        {"bars_from": int(ts[0]), "bars_to": int(ts[-1]), "bar_count": len(ts)},
        options,
        look_key(bars, options),
        timeframe="1w",
        market=f"{MARKET}|1w",
        costs={"on": pct > 0, "pct": pct, "from": data["commission_from"]},
        variants=len(data["ran"]),
        variant_sharpes=[s / math.sqrt(PER_YEAR) for s in sharpes if s is not None],
        labels=[] if pct > 0 else ["costs-off"],
        settings_key=settings_key(KIND, commission_pct=pct),
    )


# --- the text -------------------------------------------------------------------------------------


def _table(rows: dict[str, dict]) -> str:
    lines = [["", "Return a year", "Sharpe", "Worst fall", "Turnover a year"]]
    for name, row in rows.items():
        sharpe = NOT_DEFINED if row["sharpe"] is None else f"{row['sharpe']:z.2f}"
        year, fall = f"{row['year_pct']:z.1f}%", f"{row['worst_fall_pct']:.1f}%"
        lines.append([name, year, sharpe, fall, f"{row['turnover']:.1f}"])
    return table([*lines, ["Cash", "0.0%", NOT_DEFINED, "0.0%", "0.0"]])


def _spread_line(data: dict) -> str:
    if len(data["ran"]) == 1:
        return "Only one seed ran, so the luck of the draw is not shown."
    low, high = (data["rows"][_bot(data[k])]["year_pct"] for k in ("worst_seed", "best_seed"))
    return (
        f"From the worst seed ({low:z.1f}% a year) to the best ({high:z.1f}%) it is "
        f"{high - low:.1f} points a year. {LUCK}"
    )


def _less_line(words: str, found: dict) -> str:
    low, high = found["range"]
    said = "cannot be told apart" if low <= 0 <= high else "above" if low > 0 else "below"
    return (
        f"- less {words}: {found['mean']:+z.1f} points a year (95% range {low:+z.1f} to "
        f"{high:+z.1f}; first two thirds of the time {found['earlier']:+z.1f}, last third "
        f"{found['recent']:+z.1f}): {said}."
    )


def _text(data: dict) -> str:
    earlier = data["earlier_looks"]
    looks = (
        f" The ledger holds {earlier} earlier look{'' if earlier == 1 else 's'}, "
        f"so this is look {earlier + 1}."
        if earlier
        else ""
    )
    learned, read = data["learned"], data["read"]
    lines = [
        f"A learning bot beside simple plans on {', '.join(FUNDS)}.",
        f"It learned on decisions from {learned[0]} to {learned[1]} and was read on "
        f"{data['steps']} later ones, every fifth trading day from {read[0]} to {read[1]}. Daily "
        "bars from files on this computer (Yahoo Finance, regular trading hours).",
        *data["notes"],
        data["cost_note"],
        "",
        _table(data["rows"]),
        "Turnover of 1 is the whole account bought or sold once.",
        *(f"Seed {seed} was not run: {why}." for seed, why in data["missing"].items()),
        "",
        _spread_line(data),
        f"The middle seed by return a year, seed {data['middle']}:",
        *(_less_line(words, found) for words, found in data["less"].items()),
        "- its distance from equal weight: half the differences of the fund weights, "
        f"{data['distance_pct']:.1f}% on average; 0% is the same weights.",
        "",
        READ_ONCE + looks,
        LIMITS,
        data["recorded"],
    ]
    return "\n".join(lines)


# --- the call -------------------------------------------------------------------------------------


def _studied(commission_pct: float | None) -> dict:
    with call(KIND) as state:
        pct, source = cost_pct({"commission_pct": commission_pct})
    days, opened, close = _prices()
    module = _market_module()
    try:
        market = module.Market(opened, close, pct / 100, EVERY)
    except ValueError as error:
        raise ResearchError(str(error)) from None
    learn, read = market.split(days, LEARN_UNTIL)
    if not len(learn) or len(read) < LEAST_STEPS:
        raise ResearchError(
            "The long files of the eight funds start too late or end too early: the bot learns "
            f"until {LEARN_UNTIL:%Y-%m-%d} and is read from a year later on. Use longer files."
        )
    ran, missing = _ask(market, learn, read)
    plans = {_bot(seed): weights for seed, weights in ran.items()}
    plans |= _simple_plans(close, read, module.FIRST)
    walked = {name: market.walk(read, weights) for name, weights in plans.items()}
    data = {
        "ran": list(ran),
        "missing": missing,
        "learned": [f"{days[t]:%Y-%m-%d}" for t in learn[[0, -1]]],
        "read": [f"{days[t]:%Y-%m-%d}" for t in read[[0, -1]]],
        "steps": len(read),
        "commission_pct": pct,
        "commission_from": source,
        "cost_note": cost_note(pct, source),
        "notes": list(state.notes),
        "rows": {name: _row(growth, turnover) for name, (growth, turnover, _) in walked.items()},
        "returns": {name: growth - 1 for name, (growth, _, _) in walked.items()},
        "weights": plans,
        "earlier_looks": _earlier_looks(),
    }
    data |= _compared(data, days[read])
    data["recorded"] = _record(data, days, close)
    return data


def bot_test(*, commission_pct: float | None = None) -> Reading:
    """Five learning bots beside SPY held, equal weight and a trend rule, on years none has seen.

    It needs the lab and takes some minutes: give `run_python` a timeout of 600. `data["rows"]`
    holds the figures of the table, `data["returns"]` and `data["weights"]` those of each step.
    """
    try:
        data = _studied(commission_pct)
    except (LocalDataError, LabError, ResearchError) as error:
        return Reading(str(error), {})
    return Reading(_text(data), data)
