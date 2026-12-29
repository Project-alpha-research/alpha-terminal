"""One idea on many markets: one call, one row per market, the earlier part beside the recent part.

Why it is built this way: the data key lives in the terminal and `run_python` is a separate
process, so only the terminal's own `/api/backtest` route can fetch bars. That route also runs the
engine, so each market gets the same cleaning, cost, look-ahead check, try count and ledger row as
a single backtest, with no second code path. The first-line `# run:` pin names the market in
each stored script; the script's hash leaves it out, so it stays equal across markets. The whole
call keeps inside `seconds`, because when `run_python` times out it returns no output at all and
every row would be lost.

The table has counts and medians only: no rate, no cut-off, no word of judgement. The caller
reads it.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable, Mapping, Sequence

from alpha_terminal.engine.lookahead import UNCHECKED, suspected_cuts
from alpha_terminal.home.bars import DAY_DEFINITION, GAP_DAYS, JUMP_WORDS, Pacer
from alpha_terminal.home.universe import build_universe
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

# Less than this left and a market could not finish; the call stops with the rows it has.
_MIN_SECONDS = 15.0
# Kept back from one request's limit so the sweep can still print after the last answer.
_MARGIN = 5.0
HEADER = (
    "market | return/yr % | holding return/yr % | Sharpe | trades | "
    "worst fall % | holding worst fall % | commission % | tries | "
    "earlier return/yr % | earlier Sharpe | recent return/yr % | recent Sharpe | flags"
)
SURVIVORS_LINE = (
    "Stock lists hold survivors only. Each market counts as one try; "
    "a market that looks good among many is more likely luck."
)

JUMP = "price jump"
JUMP_LINE = (
    f"A price jump is a one-day move {JUMP_WORDS}. "
    "Check that it is a real price: the notes of the run name the day."
)


def _part(stats: Mapping, side: str) -> dict:
    return {
        "returnPerYearPct": stats.get(f"alpha{side}ReturnPerYearPct", 0.0),
        "sharpe": stats.get(f"alpha{side}Sharpe", 0.0),
        "trades": stats.get(f"alpha{side}Trades", 0),
        "maxDrawdownPct": stats.get(f"alpha{side}MaxDrawdownPct", 0.0),
    }


def _flags(stats: Mapping) -> list[str]:
    found = []
    cuts, trades = suspected_cuts(stats) or 0, stats.get("totalTrades", 0)
    if cuts > 0:
        found.append(f"look-ahead suspected at {cuts} cut points")
    if cuts == UNCHECKED and trades:
        found.append("not checked for look-ahead")
    if stats.get("alphaCostsOn") == 0:
        found.append("not after costs")
    if stats.get("alphaRunId", 0) == 0:
        found.append("not recorded")
    if trades == 0:
        found.append("no trades")
    if stats.get("alphaFillsOutsideBar", 0) > 0:
        found.append("fills outside the bar")
    if stats.get("alphaLeverageFlag") == 1:
        found.append("leverage above 1")
    # Bars that are not daily have neither key: they were not checked.
    if jumps := stats.get("alphaDataJumps", 0):
        found.append(f"{jumps} {JUMP}{'' if jumps == 1 else 's'}")
    if gaps := stats.get("alphaDataGaps", 0):
        found.append(f"{gaps} gap{'' if gaps == 1 else 's'} over {GAP_DAYS} days")
    return found


def row_from_answer(symbol: str, answer: Mapping) -> dict:
    """The readings of one market, taken from the stats of the route's answer."""
    stats = answer["stats"]
    return {
        "ok": True,
        "symbol": symbol,
        "returnPerYearPct": stats.get("extended", {}).get("annualizedReturn", 0.0),
        # None, never 0, when the answer has no such figure: 0 would read as a flat market.
        "holdReturnPerYearPct": stats.get("alphaHoldReturnPerYearPct"),
        "sharpe": stats.get("sharpeRatio", 0.0),
        "trades": stats.get("totalTrades", 0),
        "maxDrawdownPct": stats.get("maxDrawdownPct", 0.0),
        "holdMaxDrawdownPct": stats.get("alphaHoldMaxDrawdownPct"),
        "earlier": _part(stats, "Earlier"),
        "recent": _part(stats, "Recent"),
        "commissionPct": stats.get("alphaCostPct", 0.0),
        "trials": stats.get("alphaTrialCount", 0),
        "splitDate": stats.get("alphaSplitDate", ""),
        "runId": stats.get("alphaRunId", 0),
        "flags": _flags(stats),
    }


def summarise(rows: Sequence[Mapping], markets: int | None = None) -> dict:
    """Counts and medians over the rows. `markets` is how many were asked (rows when not given)."""
    tested = [row for row in rows if row["ok"]]

    def median(key: str) -> float | None:
        known = [row[key] for row in tested if row[key] is not None]
        return statistics.median(known) if known else None

    return {
        "markets": len(rows) if markets is None else markets,
        "tested": len(tested),
        "errors": len(rows) - len(tested),
        "gain_after_costs": sum(
            1 for r in tested if r["returnPerYearPct"] > 0 and "not after costs" not in r["flags"]
        ),
        "gain_in_both_parts": sum(
            1
            for r in tested
            if r["earlier"]["returnPerYearPct"] > 0 and r["recent"]["returnPerYearPct"] > 0
        ),
        "flagged": sum(1 for r in tested if r["flags"]),
        "median_return_per_year_pct": median("returnPerYearPct"),
        "median_hold_return_per_year_pct": median("holdReturnPerYearPct"),
        "median_sharpe": median("sharpe"),
    }


def _one(value: float | None) -> str:
    return "none" if value is None else f"{value:.1f}"


def _percent(value: float | None) -> str:
    return _one(value) if value is None else f"{_one(value)}%"


def _two(value: float | None) -> str:
    return "none" if value is None else f"{value:.2f}"


def _row_line(row: Mapping) -> str:
    if not row["ok"]:
        return f"{row['symbol']} | {row['reason']}"
    earlier, recent = row["earlier"], row["recent"]
    cells = [
        row["symbol"],
        _one(row["returnPerYearPct"]),
        _one(row["holdReturnPerYearPct"]),
        _two(row["sharpe"]),
        str(row["trades"]),
        _one(row["maxDrawdownPct"]),
        _one(row["holdMaxDrawdownPct"]),
        f"{row['commissionPct']:g}",
        str(row["trials"]),
        _one(earlier["returnPerYearPct"]),
        _two(earlier["sharpe"]),
        _one(recent["returnPerYearPct"]),
        _two(recent["sharpe"]),
        "; ".join(row["flags"]),
    ]
    return " | ".join(cells)


def _summary_line(summary: Mapping) -> str:
    return (
        f"Summary: markets {summary['markets']}, tested {summary['tested']}, "
        f"errors {summary['errors']}, gain after costs {summary['gain_after_costs']}, "
        f"gain in both parts {summary['gain_in_both_parts']}, flagged {summary['flagged']}, "
        f"median return/yr {_percent(summary['median_return_per_year_pct'])}, "
        f"median holding return/yr {_percent(summary['median_hold_return_per_year_pct'])}, "
        f"median Sharpe {_two(summary['median_sharpe'])}."
    )


def render(
    rows: Sequence[Mapping],
    summary: Mapping,
    *,
    timeframe: str,
    skipped: Sequence[str] = (),
    stopped: str = "",
    left: Sequence[str] = (),
    seconds: float = 0.0,
) -> str:
    lines = [HEADER, *(_row_line(row) for row in rows), _summary_line(summary)]
    if any(JUMP in flag for row in rows if row["ok"] for flag in row["flags"]):
        lines.append(JUMP_LINE)
    lines += skipped
    lines.append(SURVIVORS_LINE)
    if timeframe == "1d":
        lines.append(DAY_DEFINITION)
    if stopped:
        lines.append(stopped)
    if left:
        lines.append(
            f"{len(left)} of {summary['markets']} markets are left. Run the rest with "
            f"sweep(script, symbols={list(left)!r}, seconds={seconds:g})."
        )
    return "\n".join(lines)


def _failure(symbol: str, error: TerminalApiError) -> dict:
    return {"ok": False, "symbol": symbol, "reason": str(error)}


def sweep(
    script: str,
    symbols: str | Sequence[str] | None = None,
    *,
    timeframe: str = "1d",
    options: Mapping | None = None,
    seconds: float = 100.0,
    url: str | None = None,
    api: TerminalApi | None = None,
    pacer: Pacer | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> dict:
    """Run `script` on each market through the terminal and print one row per market.

    `symbols` is a list of markets or one market; without it the markets of the Home list are read.
    `api`, `pacer` and `clock` are for tests; the assistant leaves them out.
    """
    start = clock()
    own = api is None
    api = api or TerminalApi(url)
    try:
        skipped: tuple[str, ...] = ()
        if symbols is None:
            universe = build_universe(api)
            symbols, skipped = [m.symbol for m in universe.markets], universe.skipped
        elif isinstance(symbols, str):
            symbols = [symbols]
        rows, stopped = _run_markets(
            api, list(symbols), script, timeframe, options or {}, seconds, start, clock, pacer
        )
    finally:
        if own:
            api.close()
    left = list(symbols)[len(rows) :]
    summary = summarise(rows, len(symbols))
    text = render(
        rows,
        summary,
        timeframe=timeframe,
        skipped=skipped,
        stopped=stopped,
        left=left,
        seconds=seconds,
    )
    print(text)
    return {"rows": rows, "left": left, "summary": summary, "text": text}


def _run_markets(
    api: TerminalApi,
    symbols: list[str],
    script: str,
    timeframe: str,
    options: Mapping,
    seconds: float,
    start: float,
    clock: Callable[[], float],
    pacer: Pacer | None,
) -> tuple[list[dict], str]:
    pacer = pacer or Pacer()
    rows: list[dict] = []
    for symbol in symbols:
        time_left = seconds - (clock() - start)
        if time_left < _MIN_SECONDS:
            return rows, ""
        pacer.wait()
        body = {
            "engine": "python",
            "provider": "lse",
            "symbol": symbol,
            "timeframe": timeframe,
            "script": f"# run: {symbol} {timeframe}\n{script}",
            "limit": 0,
            "options": {**options, "extended_stats": True},
        }
        try:
            answer = api.post("/api/backtest", body, timeout=time_left - _MARGIN)
        except TerminalApiError as error:
            if error.status is None:
                return rows, f"Stopped at {symbol}: {str(error).rstrip('.')}."
            rows.append(_failure(symbol, error))
        else:
            rows.append(row_from_answer(symbol, answer))
    return rows, ""
