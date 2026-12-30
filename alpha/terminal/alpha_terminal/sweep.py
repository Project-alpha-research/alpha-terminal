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

from alpha_terminal.engine.benchmarks import DRAWS
from alpha_terminal.engine.clean import contracts_note
from alpha_terminal.engine.lookahead import UNCHECKED, suspected_cuts
from alpha_terminal.engine.recording import NOT_DAILY
from alpha_terminal.markets.bars import DAY_DEFINITION, GAP_DAYS, JUMP_WORDS, Pacer
from alpha_terminal.markets.universe import build_universe
from alpha_terminal.setup_lab.load import (
    MyData,
    file_line,
    from_file,
    in_my_data,
    no_file,
    not_asked,
    offer,
    which_files,
)
from alpha_terminal.terminal_api import TerminalApi, TerminalApiError

# Less than this left and a market could not finish; the call stops with the rows it has.
_MIN_SECONDS = 15.0
# Kept back from one request's limit so the sweep can still print after the last answer.
_MARGIN = 5.0
# The route had the bars and the script failed on them, so other bars would not help.
_SCRIPT_FAULT = 400
HEADER = (
    "market | return/yr % | holding return/yr % | random dates return/yr % | "
    "beat % of random dates | Sharpe | trades | "
    "worst fall % | holding worst fall % | commission % | tries | "
    "earlier return/yr % | earlier Sharpe | recent return/yr % | recent Sharpe | flags"
)
RANDOM_LINE = (
    "Random dates: the same trades in a random order on random dates, "
    f"the middle of {DRAWS:,} draws."
)
SURVIVORS_LINE = (
    "Stock lists hold survivors only. Each market counts as one try; "
    "a market that looks good among many is more likely luck."
)

SAME_TEST = "same test as run"  # a fact about the ledger, and no doubt about the figures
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
    elif stats.get("alphaBestPriceFlag"):
        fills = stats["alphaBestPriceFills"]
        found.append(f"look-ahead suspected: {fills} fills at the best price of their bar")
    elif cuts == UNCHECKED and trades:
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
    if repeated := stats.get("alphaRepeatOfRun"):
        found.append(f"{SAME_TEST} {repeated}")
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
        "randomReturnPerYearPct": stats.get("alphaRandomReturnPerYearPct"),
        "randomBeatPct": stats.get("alphaRandomBeatPct"),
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
        "source": stats.get("alphaDataSource", ""),
        "flags": _flags(stats),
        # Not a flag: it is true of every market of the call, so one line under the table says it.
        "notDaily": NOT_DAILY in stats.get("alphaNotes", ""),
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
        "flagged": sum(any(SAME_TEST not in flag for flag in r["flags"]) for r in tested),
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
        _one(row["randomReturnPerYearPct"]),
        "none" if row["randomBeatPct"] is None else f"{row['randomBeatPct']:.0f}",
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
    hint: str = "",
    my_data: MyData = False,
) -> str:
    lines = [HEADER, *(_row_line(row) for row in rows), _summary_line(summary), RANDOM_LINE]
    if any(JUMP in flag for row in rows if row["ok"] for flag in row["flags"]):
        lines.append(JUMP_LINE)
    if any(row["ok"] and row["notDaily"] for row in rows):
        lines.append(NOT_DAILY)
    files = [r["symbol"] for r in rows if r["ok"] and r["source"].startswith("My Data file")]
    contracts = contracts_note(r["symbol"] for r in rows if r["ok"] and r["symbol"] not in files)
    lines += [line for line in (file_line(files), hint, contracts) if line]
    lines += [*skipped, SURVIVORS_LINE]
    if timeframe == "1d":
        lines.append(DAY_DEFINITION)
    if stopped:
        lines.append(stopped)
    if left:
        lines.append(
            f"{len(left)} of {summary['markets']} markets are left. Run the rest with "
            f"sweep(script, symbols={list(left)!r}, seconds={seconds:g}{_rest_of(my_data, left)})."
        )
    return "\n".join(lines)


def _rest_of(my_data: MyData, left: Sequence[str]) -> str:
    """The switch for the markets that are left; it may name only these."""
    if my_data is True:
        return ", my_data=True"
    files = [symbol for symbol in left if from_file(symbol, my_data)]
    return f", my_data={files!r}" if files else ""


def _failure(symbol: str, reason: str) -> dict:
    return {"ok": False, "symbol": symbol, "reason": reason}


def _nothing_run(sentence: str) -> dict:
    print(sentence)
    return {"rows": [], "left": [], "summary": summarise([]), "text": sentence}


def sweep(
    script: str,
    symbols: str | Sequence[str] | None = None,
    *,
    timeframe: str = "1d",
    options: Mapping | None = None,
    seconds: float = 100.0,
    my_data: MyData = False,
    call: Callable[[list[str]], str] | None = None,
    url: str | None = None,
    api: TerminalApi | None = None,
    pacer: Pacer | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> dict:
    """Run `script` on each market through the terminal and print one row per market.

    `symbols` is a list of markets or one market; without it the markets of the Home list are read.
    With `my_data=True` every market is the owner's own price file of that name in My Data, and with
    a list of names only these are. `call` writes the call that a hint names for such files, for a
    caller whose user never sees the script.
    `api`, `pacer` and `clock` are for tests; the assistant leaves them out.
    """
    start = clock()
    if my_data is True and symbols is None:
        return _nothing_run(which_files("symbols"))
    own = api is None
    api = api or TerminalApi(url)
    try:
        skipped: tuple[str, ...] = ()
        if symbols is None:
            universe = build_universe(api)
            symbols, skipped = [m.symbol for m in universe.markets], universe.skipped
        elif isinstance(symbols, str):
            symbols = [symbols]
        if stray := not_asked(my_data, symbols):
            return _nothing_run(stray)
        rows, stopped, refused = _run_markets(
            api,
            list(symbols),
            _body(script, timeframe, options or {}),
            my_data,
            lambda: seconds - (clock() - start),
            pacer or Pacer(),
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
        hint=offer(refused, my_data, call or _own_call(timeframe)),
        my_data=my_data,
    )
    print(text)
    return {"rows": rows, "left": left, "summary": summary, "text": text}


def _own_call(timeframe: str) -> Callable[[list[str]], str]:
    frame = "" if timeframe == "1d" else f"timeframe={timeframe!r}, "
    return lambda names: f"sweep(script, symbols={names!r}, {frame}my_data=True)"


def _body(script: str, timeframe: str, options: Mapping) -> Callable[[str, str], dict]:
    """What the route is sent for one market and its source."""
    return lambda symbol, provider: {
        "engine": "python",
        "provider": provider,
        "symbol": symbol,
        "timeframe": timeframe,
        "script": f"# run: {symbol} {timeframe}\n{script}",
        "limit": 0,
        "options": {**options, "extended_stats": True},
    }


def _run_markets(
    api: TerminalApi,
    symbols: list[str],
    body: Callable[[str, str], dict],
    my_data: MyData,
    time_left: Callable[[], float],
    pacer: Pacer,
) -> tuple[list[dict], str, dict[str, Exception]]:
    """The rows, why it stopped early, and the markets whose bars were refused."""
    rows: list[dict] = []
    refused: dict[str, Exception] = {}
    for symbol in symbols:
        seconds = time_left()
        if seconds < _MIN_SECONDS:
            break
        own_file = from_file(symbol, my_data)
        # Before the request: the front route moves a test on an unknown name to LSE by itself.
        if own_file and not in_my_data(symbol):
            rows.append(_failure(symbol, no_file(symbol)))
            continue
        pacer.wait()
        sent = body(symbol, "userdata" if own_file else "lse")
        try:
            answer = api.post("/api/backtest", sent, timeout=seconds - _MARGIN)
        except TerminalApiError as error:
            if error.status is None:
                return rows, f"Stopped at {symbol}: {str(error).rstrip('.')}.", refused
            rows.append(_failure(symbol, str(error)))
            if error.status != _SCRIPT_FAULT:
                refused[symbol] = error
        else:
            rows.append(row_from_answer(symbol, answer))
    return rows, "", refused
