"""Whether a test was long enough to notice a small edge.

A test that shows no edge can mean two things: there is no edge, or the test was too short to see
one. `can_it_see(12)` reads that from the stored returns of run 12, and
`can_it_see(years=10, trades=40)` says it before a test is made. A prompt that leads here:
"Would I have noticed a small edge in run 12?"

Why it is built this way: a yearly Sharpe measured over some years is off by about
`1 / sqrt(years)` when the returns do not depend on each other (Lo 2002, "The Statistics of Sharpe
Ratios", Financial Analysts Journal 58(4)). Returns of a real strategy often do depend on each
other, so with a run the error is not taken from the formula: the run's own returns, without their
mean, are redrawn in blocks, and an edge is planted in each redraw. The best Sharpe that N tries
without skill would show is from Bailey and López de Prado.

This call reads a finished result and gives no signal, so it cannot look ahead. It is a reading:
the chance is printed as a number, and no limit on it chooses other words.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from hashlib import sha256
from numbers import Real
from statistics import NormalDist

import numpy as np

from alpha_core import DataError
from alpha_terminal.engine import checks
from alpha_terminal.engine.kinds import market_parts
from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.engine.montecarlo import CHUNK_CELLS, mean_block
from alpha_terminal.engine.recorded import (
    SURVIVORS,
    Reading,
    RecordedError,
    find_row,
    record_look,
    said_of,
)
from alpha_terminal.engine.run_store import RunStoreError, load_result
from alpha_terminal.engine.stats import sharpe_per_bar
from alpha_terminal.engine.trials import earlier_looks
from alpha_terminal.reports.words import NOT_DEFINED
from alpha_validation.bootstrap import stationary_bootstrap_indices
from alpha_validation.dsr import expected_max_sharpe

DRAWS = 2000
KINDS = ("run", "montecarlo", "walkforward")  # the kinds that store a result
_LINE = NormalDist().inv_cdf(0.975)  # a two-sided 5% test
_MOST = _LINE + NormalDist().inv_cdf(0.8)
_USAGE = (
    "Use a run number, can_it_see(12), or years without a run, can_it_see(years=10, trades=40); "
    "each number, and edge= too, must be above 0, and a run number is whole."
)
_UNREADABLE = ("lookahead-suspected", "fills-outside-bar")


@dataclass(frozen=True)
class _Sight:
    """What a test of `years` can see; each Sharpe is a year, `inf` where it is not defined."""

    years: float
    edge: float
    half: float  # the smallest edge seen half the time
    most: float  # the smallest edge seen 80% of the time
    chance: float  # of seeing `edge`
    line: float  # a measured Sharpe above it counts as seen

    def years_for(self, smallest: float) -> float:
        return self.years * (smallest / self.edge) ** 2

    def seen(self) -> str:
        return (
            f"A true Sharpe of {_edge(self.edge)} would be seen in {round(self.chance * 100)} "
            "of 100 such tests."
        )

    def lines(self) -> list[str]:
        needed = [
            "an unknown number of years" if math.isinf(years) else f"{years:,.1f} years"
            for years in (self.years_for(self.half), self.years_for(self.most))
        ]
        return [
            "Smallest true Sharpe a year this test can see: "
            f"{_num(self.half)} half the time, {_num(self.most)} in 80 of 100 tests.",
            f"For a true Sharpe of {_edge(self.edge)} a test needs {needed[0]} to see it half the "
            f"time, {needed[1]} to see it in 80 of 100 tests.",
        ]

    def figures(self) -> dict:
        return {
            **asdict(self),
            "years_half": self.years_for(self.half),
            "years_most": self.years_for(self.most),
        }


def _num(value: float) -> str:
    return f"{value:.2f}" if math.isfinite(value) else NOT_DEFINED


def _edge(edge: float) -> str:
    return f"{edge:.2f}" if round(edge, 2) == edge else f"{edge:g}"


def _above_zero(value: object) -> bool:
    real = isinstance(value, Real) and not isinstance(value, bool)
    return real and math.isfinite(value) and value > 0


def _by_formula(years: float, edge: float) -> _Sight:
    root = math.sqrt(years)
    chance = NormalDist().cdf(edge * root - _LINE)
    return _Sight(years, edge, _LINE / root, _MOST / root, chance, _LINE / root)


def _redraws(x: np.ndarray, run: int) -> tuple[np.ndarray, np.ndarray]:
    """The mean and the sample deviation of each redraw of `x`, in blocks."""
    n = len(x)
    seed = int.from_bytes(sha256(f"can-it-see:{run}".encode()).digest()[:8])
    rng = np.random.default_rng(seed)
    size = max(1, CHUNK_CELLS // n)
    means, spreads = [], []
    for start in range(0, DRAWS, size):
        drawn = x[
            stationary_bootstrap_indices(
                n, mean_block=mean_block(n), n_resamples=min(size, DRAWS - start), rng=rng
            )
        ]
        means.append(drawn.mean(axis=1))
        spreads.append(drawn.std(axis=1, ddof=1))
    return np.concatenate(means), np.concatenate(spreads)


def _from_returns(returns: np.ndarray, per_year: float, run: int, edge: float) -> _Sight:
    """The same figures from the returns themselves, with an edge planted in each redraw."""
    spread = float(returns.std(ddof=1))
    means, spreads = _redraws(returns - returns.mean(), run)
    # A redraw of a run with few trades can hold no return that differs. It has no Sharpe, so it
    # sets no line and sees no edge, however large. The bound only catches rounding.
    varies = spreads > 1e-9 * spread
    null = means[varies] / spreads[varies] * math.sqrt(per_year)
    line = float(np.percentile(null, 97.5))
    need = np.full(DRAWS, np.inf)
    need[varies] = (line - null) * spreads[varies] / spread
    half, most = _percentile(need, 50), _percentile(need, 80)
    return _Sight(len(returns) / per_year, edge, half, most, float(np.mean(need < edge)), line)


def _percentile(need: np.ndarray, share: float) -> float:
    # Between two infinities the interpolation gives nan, where infinity is meant.
    with np.errstate(invalid="ignore"):
        found = float(np.percentile(need, share))
    return math.inf if math.isnan(found) else found


def _luck(row: Mapping, years: float) -> tuple[int, float] | None:
    """The tries on this market so far and the best Sharpe they would show without skill."""
    tries = earlier_looks(read_rows(), row["market"], "")[0]
    return (tries, expected_max_sharpe(1 / years, tries)) if tries >= 2 else None


def _head(row: Mapping, held: str, years: float) -> list[str]:
    symbol, frame = market_parts(row)
    pct = (row.get("costs") or {}).get("pct")
    cost = f"commission {pct:.2f}% a side" if pct else "not after costs"
    if pct is None:  # a run that ended with an error stores no rate, which is not a rate of 0
        cost = "its commission was not recorded"
    line = f"Run {row['run_index']}: {symbol} {frame}, {years:.1f} years ({held}), "
    lines = [f"{line}{cost}.", *said_of(row)]
    if row["kind"] == "walkforward":
        lines.append("These are the returns of its best settings, chosen on the same bars.")
    return lines


def _sharpe_range(row: Mapping, returns: np.ndarray, per_year: float) -> tuple[float, float]:
    """The 95% range of the Sharpe of `returns`; 0 and 0 when it was not computed.

    A walk-forward's row holds the range of its joined test returns, and its stored result holds the
    returns of its best settings. The range beside their Sharpe is therefore worked out here.
    """
    if row["kind"] != "walkforward":
        readings = row.get("readings") or {}
        return readings.get("alphaSharpeLow") or 0.0, readings.get("alphaSharpeHigh") or 0.0
    if len(returns) > checks.SHARPE_INTERVAL_MAX_BARS:
        return 0.0, 0.0
    try:
        return checks.sharpe_interval(returns, per_year) or (0.0, 0.0)
    except DataError:
        return 0.0, 0.0


def _reading_lines(
    row: Mapping, sharpe: float, sight: _Sight, low: float, high: float
) -> list[str]:
    """The measured Sharpe beside its line and its range, and the sentence that tells them apart."""
    ranged = (low, high) != (0.0, 0.0)
    measured = (
        f"Sharpe {sharpe:.2f} a year. Above {_num(sight.line)} it counts as seen "
        f"(a two-sided 5% test on {DRAWS:,} redraws without an edge)."
    )
    shown = f"Its 95% range: {low:.2f} to {high:.2f}." if ranged else ""
    lines = [f"{measured} {shown or 'Its Sharpe range was not computed.'}"]
    if any(label in _UNREADABLE for label in row.get("labels") or []):
        return [
            *lines,
            "Not readable: this run may use prices nobody could trade, so its Sharpe says nothing "
            "about an edge.",
            sight.seen(),
        ]
    if not ranged:
        return [*lines, sight.seen()]
    if high < 0:
        return [*lines, "The Sharpe range lies below 0.", sight.seen()]
    if low > 0:
        reading = (
            f"The Sharpe range lies above 0. {sight.seen()} In short tests, the edges that show "
            "are often larger than the true ones."
        )
    else:
        missed = 100 - round(sight.chance * 100)
        reading = (
            f"No edge was seen. {sight.seen()} In the other {missed} it would be missed, and then "
            "the test could not tell."
        )
    lines.append(reading)
    if (low > 0) != (sharpe > sight.line):
        lines.append("The two methods do not agree here: the Sharpe is close to the line.")
    return lines


def _look(row: Mapping, edge: float) -> tuple[list[str], dict]:
    """The lines about a run that has a result, or that ended before it had one."""
    if "error" in (row.get("labels") or []):
        count, per_year = row.get("bar_count") or 0, row.get("bars_per_year")
        head = _head(row, f"{count:,} bars", count / per_year if per_year else 0.0)
        return [*head, "Not tested: this run ended with an error."], {}
    result = load_result(row.get("result_sha256") or "")
    returns = np.array(result["returns"], dtype="float64")
    per_year = float(result.get("bars_per_year") or 0.0)
    years = len(returns) / per_year if per_year else 0.0
    head = _head(row, f"{len(returns):,} returns", years)
    if not result["trades"]:
        return [*head, "Not tested: this run made no trades."], {"years": years}
    per_bar = sharpe_per_bar(returns)
    if not per_year or len(returns) < 3 or per_bar is None:
        few = "Its returns are too few or do not vary, so nothing can be read from them."
        return [*head, few], {"years": years}
    sight = _from_returns(returns, per_year, row["run_index"], edge)
    sharpe = per_bar * math.sqrt(per_year)
    low, high = _sharpe_range(row, returns, per_year)
    lines = [*head, *_reading_lines(row, sharpe, sight, low, high), *sight.lines()]
    figures = {**sight.figures(), "sharpe": sharpe}
    if luck := _luck(row, years):
        figures["tries"], figures["luck"] = luck
        lines.append(
            f"Luck alone: the best of {luck[0]} tries without skill would show a Sharpe of about "
            f"{luck[1]:.2f} a year (all tries on this market so far, taken as independent)."
        )
    return lines, figures


def _of_run(run: int, edge: float) -> Reading:
    try:
        row = find_row(run)
        if row.get("kind") not in KINDS:
            raise RecordedError(
                f"Run {run} keeps no daily returns. Use years= and trades= instead."
            )
        lines, figures = _look(row, edge)
    except (RecordedError, RunStoreError, LedgerError) as error:
        return Reading(str(error), {})
    recorded = record_look(row, "can_it_see", {"edge": edge})
    return Reading("\n".join([*lines, SURVIVORS, recorded]), figures)


def _of_years(years: float, trades: float | None, edge: float) -> Reading:
    sight = _by_formula(years, edge)
    figures = sight.figures()
    lines = [f"A test of {years:g} years, by formula.", *sight.lines(), sight.seen()]
    if trades is not None:
        figures["trade_half"], figures["trade_most"] = (
            z / math.sqrt(trades) for z in (_LINE, _MOST)
        )
        lines.append(
            f"With {trades:g} trades, the smallest mean gain a trade it can see, in units of the "
            f"spread of one trade: {figures['trade_half']:.2f} half the time, "
            f"{figures['trade_most']:.2f} in 80 of 100 tests."
        )
    lines.append(
        "This holds for returns that do not depend on each other. Real returns often need more."
    )
    return Reading("\n".join(lines), figures)


def can_it_see(
    run: int | None = None,
    *,
    years: float | None = None,
    trades: float | None = None,
    edge: float = 0.5,
) -> Reading:
    """How likely it is that a test was too short to see a true yearly Sharpe of `edge`.

    Give the number of a recorded run, or `years` (and `trades`) for a test not made yet. Only a
    look at a run writes a ledger row, and it adds no try.
    """
    given = [value for value in (run, years, trades, edge) if value is not None]
    alone = run is not None and years is None and trades is None
    if not all(map(_above_zero, given)) or not (alone or (run is None and years is not None)):
        return Reading(_USAGE, {})
    if run is not None:
        # The runs table holds a run number as 12.0, and numpy has integers of its own.
        return _of_run(int(run), float(edge)) if run == int(run) else Reading(_USAGE, {})
    return _of_years(float(years), trades, float(edge))
