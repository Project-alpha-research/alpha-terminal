"""Where the return of one recorded run comes from, and whether it is still there.

`where_from(12)` reads run 12 in four ways: against holding the same market (and SPY), in calm and
in wild markets, before and after a change of its mean, and by calendar year. A prompt that leads
here: "Where does the return of my newest backtest come from, and is it still there?"

Why it is built this way: the maths is carried and is not repeated here. The market model is that of
Sharpe (1964) and Jensen (1968) with Newey-West errors, the two states are Hamilton's (1989) and the
change points are those of PELT (Killick and others 2012). The two states and the change points are
found on the whole period, later bars included. So all of this describes the past, the text says so,
and nothing here may feed a trade.

The report page shows the same lines. It fetches nothing, so it leaves SPY out, and the finished
lines are kept in a small file under the hashes of the result and of its bars: a later scan reads
them and fits no model again. They depend on nothing else, so the same rows give the same page.
The packages behind the maths load slowly, so they are imported only when lines are worked out.
"""

from __future__ import annotations

import contextlib
import json
import math
from collections.abc import Callable, Mapping
from io import BytesIO

import numpy as np
import pandas as pd

from alpha_terminal.engine.clean import lookup
from alpha_terminal.engine.ledger import tested_on
from alpha_terminal.engine.recorded import (
    SURVIVORS,
    Recorded,
    RecordedError,
    load_run,
    record_look,
)
from alpha_terminal.engine.run_store import RunStoreError, load_data, load_result
from alpha_terminal.files import write_whole
from alpha_terminal.markets.universe import WEEKEND_DROPPED
from alpha_terminal.paths import state_dir
from alpha_terminal.reports.words import NOT_DEFINED
from alpha_terminal.terminal_api import TerminalApiError
from alpha_terminal.text import Reading, day, table

SCHEMA = "AlphaReturnSourceV4"  # change it when a line changes, so that kept lines are made again
FOLDER = "return_source"
BEST_DAYS = 5
DAY_SECONDS = 86_400
MIN_RETURNS = 60  # what each of the three carried functions asks for
CHANCE = 0.01  # from this p on, the warning stands beside the split; the split is always shown
MAX_BARS = 60_000  # above it the two states and the change points take minutes
FLAT = "Nothing can be measured: the returns of this run do not vary."
NO_SHARE = "no share, because the total is not a gain"
NO_CHANGE = (
    "No change found. This check sees only very large changes, so an edge that faded slowly would "
    "not show here."
)
TOO_LONG = f"Not worked out: more than {MAX_BARS:,} returns would take minutes."
MISSING = (
    "Not worked out: this run's stored result or bars are missing or damaged. "
    "Run the test again to store them."
)
TITLES = (
    ("market", "1. The market's own move"),
    ("states", "2. Calm and wild markets"),
    ("changes", "3. When it changed"),
    ("years", "4. Years"),
)
Parts = dict[str, list[str]]


def _pct(value: float | None) -> str:
    # Adding 0 turns a rounded -0.0 into 0.0.
    return NOT_DEFINED if value is None else f"{round(value * 100, 1) + 0.0:.1f}%"


def _said(error: ValueError) -> str:
    return f"Not measured: {error}."


def _too_few(count: int) -> str:
    """The sentence for a part with too few returns; empty when there are enough."""
    if count >= MIN_RETURNS:
        return ""
    return f"Not measured: this part needs at least {MIN_RETURNS} returns, and there are {count}."


def moves_on(ts: np.ndarray, before: int, bars: pd.DataFrame) -> np.ndarray:
    """The market's return into each time of `ts` from the one before it, close to close.

    `before` is the time the first return starts from. nan where the market has no bar at one of the
    two times, so a day that only one side traded never puts two returns of different length beside
    each other.
    """
    closes = pd.Series(bars["close"].to_numpy(dtype="float64"), index=bars["ts"].to_numpy())
    closes = closes[~closes.index.duplicated(keep="last")]
    return closes.reindex(np.r_[before, ts]).pct_change(fill_method=None).to_numpy()[1:]


def _start(ts: np.ndarray, bars: pd.DataFrame) -> int:
    """The time of the run's bar before its first return."""
    times = bars["ts"].to_numpy()
    return int(times[max(0, int(np.searchsorted(times, ts[0])) - 1)])


def against(returns: np.ndarray, market: np.ndarray, per_year: float, name: str) -> list[str]:
    """How much of the returns is the move of `name`, and what is left with its range."""
    from alpha_validation.attribution import market_attribution

    both = np.isfinite(market)
    if few := _too_few(int(both.sum())):
        return [f"Against holding {name}: {few}"]
    try:
        found = market_attribution(returns[both], market[both], periods_per_year=per_year)
    except ValueError as error:
        return [f"Against holding {name}: {_said(error)}"]
    left, t = found["alpha_per_bar"], found["alpha_t"]
    ranged = "it has no range"
    if math.isfinite(t) and t != 0:
        wide = 1.96 * abs(left / t)
        low, high = ((left + side * wide) * per_year for side in (-1, 1))
        ranged = f"95% range {_pct(low)} to {_pct(high)}"
    missing = int((~both).sum())
    gone = f" {missing} returns have no matching bar and are left out." if missing else ""
    return [
        f"Against holding {name}: slope {found['beta']:.2f}; {found['r_squared']:.0%} of the ups "
        f"and downs explained; left over {_pct(found['alpha_annual'])} a year ({ranged}).{gone}"
    ]


def _differ(calm: np.ndarray, wild: np.ndarray) -> bool:
    """Whether the wild moves are wider than the calm ones by more than chance.

    The test is that of Brown and Forsythe (1974), because fat tails seldom mislead it. The two
    states alone prove nothing: they always describe fat tails better than one normal distribution.
    """
    from scipy.stats import levene

    if min(len(calm), len(wild)) < 2 or np.std(wild) <= np.std(calm):
        return False
    return bool(levene(calm, wild, center="median").pvalue < CHANCE)


def _state_lines(
    returns: np.ndarray, market: np.ndarray, ts: np.ndarray, per_year: float
) -> list[str]:
    """The run in the two volatility states of its own market, when it has two."""
    from alpha_validation.regimes import returns_by_regime, volatility_regimes

    both = np.isfinite(market)
    returns, market = returns[both], market[both]
    if few := _too_few(len(returns)):
        return [few]
    if len(returns) > MAX_BARS:
        return [TOO_LONG]
    unit = "day" if float(np.median(np.diff(ts))) == DAY_SECONDS else "bar"
    try:
        found = volatility_regimes(market, k=2)
        if not found["converged"]:
            return [f"No two states were found: {found['reason']}."]
        if found["one_state"]:
            return [
                "No calm and wild markets were found: this market moved about "
                f"{_pct(float(np.std(market)))} a {unit} all the time."
            ]
        split = returns_by_regime(
            returns, market, found["causal_state"], periods_per_year=per_year, k=2
        )
    except ValueError as error:
        return [_said(error)]
    # A bar gets its state from the bar before it, so the bars called wild can still move less.
    state = np.asarray(found["causal_state"])
    calm, wild = (market[state == number] for number in (0, 1))
    moved = [float(np.std(moves)) if len(moves) else None for moves in (calm, wild)]
    move = "Market's daily move" if unit == "day" else "Market's move a bar"
    rows = [["Market", "Bars", move, "Average return a year", "Sharpe", "Share of the return"]]
    for word, size, row in zip(("calm", "wild"), moved, split["regimes"], strict=True):
        sharpe, share = row["strategy_sharpe"], row["share_of_log_return"]
        rows.append(
            [
                word,
                f"{row['bars']:,}",
                _pct(size),
                _pct(row["strategy_annual_mean"]),
                NOT_DEFINED if sharpe is None else f"{sharpe:.2f}",
                "no share" if share is None else f"{share:.0%}",
            ]
        )
    lines = [table(rows)]
    if split["strategy_total_log_return"] <= 0:
        lines.append(f"Shares: {NO_SHARE}.")
    if not _differ(calm, wild):
        lines.append(
            f"The state of the {unit} before did not tell calm {unit}s from wild {unit}s here, so "
            "do not use this split."
        )
    return [
        *lines,
        "Average return a year, not compounded. The two states were fitted on the whole period, so "
        "this describes the past and is not a signal.",
    ]


def _made(stretch: np.ndarray, per_year: float) -> str:
    """What one stretch between two changes made: its average a year, or, when it is shorter than a
    year, the whole of it. A few wild weeks times the bars of a year are a loss nobody can have."""
    if len(stretch) >= per_year:
        return f"{_pct(float(stretch.mean()) * per_year)} a year"
    # An account that is gone stays gone.
    whole = float(np.prod(np.maximum(1 + stretch, 0))) - 1
    return f"{_pct(whole)} in {len(stretch)} bars"


def _change_lines(returns: np.ndarray, ts: np.ndarray, per_year: float) -> list[str]:
    """The dates on which the mean return changed, with what the run made before and after."""
    from alpha_validation.changepoints import change_points

    if few := _too_few(len(returns)):
        return [few]
    if len(returns) > MAX_BARS:
        return [TOO_LONG]
    try:
        found = change_points(returns, model="l2")
    except ValueError as error:
        return [_said(error)]
    if not found["breaks"]:
        return [NO_CHANGE]
    made = [_made(returns[one["start"] : one["end"]], per_year) for one in found["segments"]]
    changes = [
        f"{day(int(ts[at]))}: {before} to {after}"
        for at, before, after in zip(found["breaks"], made, made[1:], strict=False)
    ]
    yearly = " (a year: not compounded)" if any(one.endswith(" a year") for one in made) else ""
    return [
        f"The average return changed on {'; '.join(changes)}{yearly}. "
        "The dates were found with hindsight and are a best guess: unless the change is very "
        "large, the true day can be a year or more away. A wild stretch can look like a change too."
    ]


def _year_lines(returns: np.ndarray, ts: np.ndarray) -> list[str]:
    """The return of each calendar year, and the share of the total made on the best days."""
    days = pd.to_datetime(ts, unit="s")
    if (returns <= -1).any():
        return ["Not measured: the account was lost."]
    logs = pd.Series(np.log1p(returns), index=days)
    years = np.expm1(logs.groupby(logs.index.year).sum())
    total = float(logs.sum())
    best = float(logs.groupby(logs.index.normalize()).sum().nlargest(BEST_DAYS).sum())
    share = f"{best / total:.0%} of the total" if total > 0 else NO_SHARE
    return [
        ", ".join(f"{year} {_pct(value)}" for year, value in years.items())
        + ". The first and the last year can be incomplete.",
        f"Best {BEST_DAYS} days: {share}.",
    ]


def work_out(result: Mapping, bars: pd.DataFrame) -> Parts:
    """The lines of the four parts, from a stored result and its bars alone."""
    returns = np.asarray(result.get("returns") or [], dtype="float64")
    ts = np.asarray(result.get("ts") or [], dtype="int64")
    per_year = float(result.get("bars_per_year") or 0.0)
    if len(returns) != len(ts) or per_year < 1:
        return {name: ["Not measured: the run is too short."] for name, _ in TITLES}
    if not np.ptp(returns) > 0:
        return {name: [FLAT] for name, _ in TITLES}
    market = moves_on(ts, _start(ts, bars), bars)
    return {
        "market": against(returns, market, per_year, "this market"),
        "states": _state_lines(returns, market, ts, per_year),
        "changes": _change_lines(returns, ts, per_year),
        "years": _year_lines(returns, ts),
    }


def _kept(sha: str, candles: str, make: Callable[[], Parts]) -> Parts:
    """The lines kept for this result and these bars; made and kept when there are none."""
    path = state_dir() / FOLDER / f"{sha}-{candles}.json"
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
        if found["schema"] == SCHEMA:
            return {name: [str(line) for line in found["parts"][name]] for name, _ in TITLES}
    except (OSError, ValueError, KeyError, TypeError):
        pass  # none yet, or a damaged one: it is made again below
    parts = make()
    raw = json.dumps({"schema": SCHEMA, "parts": parts}, sort_keys=True).encode()
    # When they cannot be kept the lines are still right; the next reader works them out again.
    with contextlib.suppress(OSError):
        write_whole(path, raw)
    return parts


def _parts(row: Mapping) -> Parts:
    """The four parts of a ledger row; `RunStoreError` when its files are missing or damaged."""
    sha = row.get("result_sha256") or ""
    entries = [d for d in row.get("data") or [] if d.get("name") == "candles"]
    candles = entries[0]["sha256"] if entries else ""
    result, raw = load_result(sha), load_data(candles)

    def make() -> Parts:
        return work_out(result, pd.read_csv(BytesIO(raw), float_precision="round_trip"))

    return _kept(sha, candles, make)


def _split_line(row: Mapping) -> str:
    """The run's own split reading. It stands here always: the check above misses slow changes."""
    readings = row.get("readings") or {}
    earlier, recent = (
        readings.get(f"alpha{part}ReturnPerYearPct") for part in ("Earlier", "Recent")
    )
    if earlier is None or recent is None:
        return "Return a year of the earlier and the recent part: not on record."
    return (
        f"Return a year: {earlier:.1f}% in the earlier part, {recent:.1f}% in the recent part "
        "(the last third of the time)."
    )


def _joined(row: Mapping, parts: Parts, spy: str | None = None) -> list[tuple[str, list[str]]]:
    more = {"changes": [_split_line(row)], "market": [spy] if spy else []}
    return [(title, [*parts[name], *more.get(name, [])]) for name, title in TITLES]


def page_parts(row: Mapping) -> list[tuple[str, list[str]]]:
    """The report page's titles and lines. Nothing is fetched, so SPY is not among them."""
    try:
        return _joined(row, _parts(row))
    except RunStoreError:
        return [("", [MISSING])]


def _spy_line(rec: Recorded) -> str | None:
    """The run against SPY; a reason when SPY is left out, and None when there is nothing to set
    beside it: the run is on SPY, or its returns do not vary."""
    # Here and not at the top: Setup Lab imports the report page, and the page imports this module.
    from alpha_terminal.setup_lab import SetupLabError, load_bars

    name = tested_on(rec.row)[0].upper()
    plain, frame = rec.market
    returns, ts = (np.asarray(rec.result[key]) for key in ("returns", "ts"))
    if plain == "SPY" or not len(returns) or not np.ptp(returns) > 0:
        return None
    if frame != "1d":
        return "SPY is left out: it is read for daily runs only."
    if name.endswith("_LONG"):
        return (
            "SPY is left out: this run is on a long file, which holds the session alone, and LSE's "
            "bars of SPY also hold the hours before and after it."
        )
    if (found := lookup(name)) not in WEEKEND_DROPPED:
        known = f"{name} is not a stock or a fund" if found else f"the class of {name} is not known"
        return f"SPY is left out: {known}."
    try:
        spy = load_bars("SPY")
    except (TerminalApiError, SetupLabError):
        return "SPY is left out: its daily bars could not be loaded."
    return " ".join(against(returns, moves_on(ts, _start(ts, rec.bars), spy), rec.per_year, "SPY"))


def where_from(run: int) -> Reading:
    """Where the return of the recorded backtest `run` comes from; the text is for `print`."""
    try:
        rec = load_run(run)
        parts = _parts(rec.row)
    except RecordedError as error:
        return Reading(str(error), {})
    except RunStoreError:
        return Reading(MISSING, {})
    shown = _joined(rec.row, parts, _spy_line(rec))
    lines = [rec.headline(), *(f"{title}:{_flow(said)}" for title, said in shown)]
    lines.append(
        "A slope is an average over the whole time. What is left over can also be luck. "
        + SURVIVORS
    )
    lines.append(record_look(rec.row, "where_from", {}))
    return Reading("\n".join(lines), dict(shown))


def _flow(said: list[str]) -> str:
    """The lines of one part after its title; a table starts on a line of its own."""
    text = "\n".join(said)
    return ("\n" if "\n" in said[0] else " ") + text
