"""What to look at next: from what a recorded run shows, or from the owner's own words.

Example prompts: "What should I check next?" and "I think it only works in bull markets. How do I
check that?"

    from alpha_terminal.next_check import next_check, find_check
    print(next_check(12)); print(find_check("only works in bull markets"))

Why it is built this way: the product has many checks and the owner has one worry. The worries and
their calls stand in one table (`checks.toml`); this module only decides which of them a run gives
a reason for, and in what order. It reads the ledger row and the stored result of a finished run,
starts no test and writes no row, so asking costs no try and there is nothing here that could look
ahead. It names calls and grades nothing: stopping is always one of the choices.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from heapq import nlargest

from alpha_terminal.checks import SHOWN, Check, search, shown
from alpha_terminal.engine.checks import break_even_cost
from alpha_terminal.engine.ledger import LedgerError, read_rows
from alpha_terminal.engine.recorded import (
    RERUN_KINDS,
    SURVIVORS,
    RecordedError,
    find_row,
    load_run,
    said_of,
    script_doubts,
)
from alpha_terminal.engine.run_store import RunStoreError, load_result
from alpha_terminal.reports.words import KIND_WORDS, market_parts
from alpha_terminal.text import Reading, cut, day

# These numbers only choose the order of suggestions. Nothing is refused by them, and no word on
# the run comes from them.
FEW_TRADES = 30
COST_ROOM = 3  # times the commission used
BEST_TRADES = 5
MANY_TRIES = 20
DEEP_FALL_PCT = 30

STOP_HERE = "Or stop here. Each further test on the same bars makes a lucky result more likely."
EXAMPLE_RUN = 12
SETUP_ORDER = (
    "what-i-meant",
    "just-the-market-setup",
    "bull-or-bear-setup",
    "other-markets-setup",
    "which-part",
)
# The rows about one setup on one market, with the call that wrote the row when it is one of ours
# above: a comparison is not sent to the same comparison again.
SETUP_KINDS = {
    "setup_lab": "",
    "setup_trade": "",
    "setup_compare": "compare_setup",
    "when_it_works": "when_it_works",
    "take_apart": "take_apart",
}


class _Run:
    """The readings of one run. A reading that the row lacks is None, and then nothing is seen."""

    def __init__(self, row: Mapping, trades: Sequence[Mapping]) -> None:
        self.row, self.trades = row, trades
        self.readings = row.get("readings") or {}
        self.costs = row.get("costs") or {}

    def pair(self, first: str, second: str) -> tuple[float, float] | None:
        found = self.readings.get(first), self.readings.get(second)
        return None if None in found else found


def _doubted(run: _Run) -> str:
    return " ".join(script_doubts(run.row))


def _few_trades(run: _Run) -> str:
    trades = run.readings.get("totalTrades")
    ends = run.pair("alphaSharpeLow", "alphaSharpeHigh")
    said = []
    if trades is not None and trades < FEW_TRADES:
        said.append(f"It made {trades} {'trade' if trades == 1 else 'trades'}.")
    if ends and ends[0] < 0 < ends[1]:
        said.append(f"Its Sharpe range is {ends[0]:.2f} to {ends[1]:.2f}, with 0 inside.")
    return " ".join(said)


def _losing(run: _Run) -> str:
    net = run.readings.get("netProfit")
    return f"It lost {-net:,.0f}." if net is not None and net < 0 else ""


def _market(run: _Run) -> str:
    years = run.pair("alphaReturnPerYearPct", "alphaHoldReturnPerYearPct")
    if not years or years[1] < years[0]:
        return ""
    return f"It made {years[0]:.1f}% a year, and holding the market made {years[1]:.1f}%."


def _costs(run: _Run) -> str:
    used, total = run.costs.get("pct"), run.costs.get("total")
    if used is None:
        return ""
    if used == 0:
        return "It was tested without costs."
    net = run.readings.get("netProfit")
    if net is None or total is None:
        return ""
    rate = break_even_cost(net, total, used)
    if rate is None or rate >= COST_ROOM * used:
        return ""
    return f"Its profit is used up at about {rate:.2f}% a side, and it paid {used:.2f}%."


def _start(run: _Run) -> str:
    parts = run.pair("alphaEarlierSharpe", "alphaRecentSharpe")
    if not parts or not parts[0] * parts[1] < 0:
        return ""
    return f"Its Sharpe changed sign: {parts[0]:.2f} earlier, {parts[1]:.2f} recently."


def _lucky(run: _Run) -> str:
    net, gains = run.readings.get("netProfit"), [t.get("pnl") or 0.0 for t in run.trades]
    if net is None or net <= 0 or not gains:
        return ""
    if sum(gains) - sum(nlargest(BEST_TRADES, gains)) > 0:
        return ""
    return f"Without its {BEST_TRADES} best trades it made no profit."


def _tries(run: _Run) -> str:
    tries = run.readings.get("alphaTrialCount")
    if tries is None or tries < MANY_TRIES:
        return ""
    return f"This market had {tries} tries when it ran."


def _fall(run: _Run) -> str:
    fall = run.readings.get("maxDrawdownPct")
    return f"Its worst fall was {fall:.1f}%." if fall is not None and fall > DEEP_FALL_PCT else ""


def _shaky(run: _Run) -> str:
    # `stress` takes a plain backtest only; for a Monte Carlo it would name another run.
    plain = run.row.get("kind") == "run"
    return "It was tested on one set of prices only." if plain else ""


# What a run can show and the worry of the table it leads to, in the order of the offers. Each
# function says in words what was seen, or gives "" when there was nothing to see.
SEEN: dict[str, Callable[[_Run], str]] = {
    "read-the-future": _doubted,
    "few-trades": _few_trades,
    "losing": _losing,
    "just-the-market": _market,
    "cost-fragile": _costs,
    "start-date": _start,
    "lucky-trades": _lucky,
    "many-tries": _tries,
    "deep-fall": _fall,
    "shaky": _shaky,
}


def _looks(run: int) -> dict[str, int]:
    """The calls already made on the run, each with the row of its newest look.

    A look by `record_look` names its call in `look`; `stress` writes its own kind. Both keep the
    number of the run they looked at in their options.
    """
    found = {}
    for row in read_rows():
        if (row.get("options") or {}).get("run") == run:
            found[row.get("look") or row.get("kind")] = row["run_index"]
    return found


def _names(checks: Sequence[Check]) -> str:
    """The worries of one call as one heading."""
    first, *others = (check.words for check in checks)
    return "; ".join([first, *(words[0].lower() + words[1:] for words in others)])


def _block(number: int, checks: Sequence[Check], run: int, seen: Mapping[str, str]) -> list[str]:
    """One call with the worries that lead to it, as the lines of one numbered entry."""
    said = " ".join(seen[check.id] for check in checks if seen.get(check.id))
    return [
        f"{number}. {_names(checks)}",
        *([f"   Seen: {said}"] if said else []),
        f"   Often: {'. '.join(check.cause for check in checks)}.",
        f"   Code: {checks[0].code(run)}",
        f"   It tells {'; and '.join(check.reason for check in checks)}.",
        f"   Cost: {checks[0].cost}.",
    ]


def _offer(
    row: Mapping, seen: Mapping[str, str], looked: Mapping[str, int]
) -> tuple[list[str], dict]:
    """The calls behind the worries of `seen`, in its order: three in full, the others by name."""
    run, ready = row["run_index"], {check.id: check for check in shown()}
    calls: dict[tuple[str, str], list[Check]] = {}
    for check in (ready[name] for name in seen if name in ready):
        calls.setdefault((check.module, check.function), []).append(check)
    already = {name: looked[name] for _, name in calls if name in looked}
    fresh = [checks for (_, name), checks in calls.items() if name not in looked]
    lines = []
    for number, checks in enumerate(fresh[:SHOWN], start=1):
        lines += _block(number, checks, run, seen)
    if not fresh:
        lines.append("No other check in the table answers to what this run shows.")
    if later := [f'"{check.words}"' for checks in fresh[SHOWN:] for check in checks]:
        lines.append(f"Also there: {', '.join(later)}. Give one to find_check to see its call.")
    if already:
        told = ", ".join(f"{name} (run {number})" for name, number in already.items())
        lines.append(f"Already looked at: {told}.")
    offers = [
        {
            "worries": [check.id for check in checks],
            "function": checks[0].function,
            "code": checks[0].code(run),
        }
        for checks in fresh[:SHOWN]
    ]
    return lines, {"run": run, "offers": offers, "already": already}


def _head(row: Mapping) -> str:
    symbol, frame = market_parts(row)
    kind = KIND_WORDS.get(row.get("kind"), str(row.get("kind")))
    pct = (row.get("costs") or {}).get("pct")
    cost = f"commission {pct:.2f}% a side" if pct else "not after costs"
    if pct is None:
        cost = "its commission was not recorded"
    dates = f"{day(row.get('bars_from'))} to {day(row.get('bars_to'))}"
    line = f"Run {row['run_index']}: {kind}, {cut(symbol, 40)} {frame}, {dates}, {cost}."
    # A doubt about the script stands beside the check it leads to.
    return " ".join([line, *(said for said in said_of(row) if said not in script_doubts(row))])


def _of_backtest(row: Mapping) -> Reading:
    notes, trades = [], []
    try:
        trades = load_result(row.get("result_sha256") or "")["trades"]
    except RunStoreError as error:
        # The row still holds most of the readings; only the best trades are not seen.
        notes = [str(error)]
    run = _Run(row, trades)
    seen = {name: said for name, look in SEEN.items() if (said := look(run))}
    lines, data = _offer(row, seen, _looks(row["run_index"]))
    return Reading("\n".join([_head(row), *notes, *lines, SURVIVORS, STOP_HERE]), data)


def _of_setup(row: Mapping) -> Reading:
    run, options = row["run_index"], row.get("options") or {}
    # The row keeps no rule, so its later looks cannot be told from those at another setup.
    own = SETUP_KINDS[row["kind"]]
    lines, data = _offer(row, dict.fromkeys(SETUP_ORDER, ""), {own: run} if own else {})
    text = [
        _head(row),
        f"Use the same df and rule as in run {run}. In the code, write symbol "
        f"{cut(market_parts(row)[0], 40)} and warmup {options.get('warmup', 0)}.",
        *lines,
        "conditions is your rule in parts: a plain name for each part, with its function.",
        SURVIVORS,
        STOP_HERE,
    ]
    return Reading("\n".join(text), data)


def next_check(run: int) -> Reading:
    """At most three calls that look into what the recorded run `run` shows. It tests nothing."""
    try:
        row = find_row(run)
    except RecordedError as error:
        return Reading(str(error), {})
    kind, base = row.get("kind"), (row.get("options") or {}).get("run")
    if row.get("error") or "error" in (row.get("labels") or []):
        return Reading(f"Run {run} ended with an error. Repair the script first.", {})
    try:
        if kind == "walkforward":
            load_run(run)  # always refuses, and says which settings to run first
        if kind in RERUN_KINDS:
            return _of_backtest(row)
        if kind in SETUP_KINDS:
            return _of_setup(row)
    except RecordedError as error:
        return Reading(f"{error}\n{STOP_HERE}", {})
    except LedgerError as error:
        return Reading(str(error), {})
    if base is not None:
        return Reading(f"Run {run} is a closer look at run {base}. Ask about run {base}.", {})
    named = KIND_WORDS.get(kind, str(kind))
    return Reading(
        f"Run {run} is of the kind {named}, and no check here reads that. "
        "Ask about a backtest or a Setup Lab run.",
        {},
    )


def _examples(checks: Sequence[Check]) -> list[str]:
    """What in the code shown is only an example."""
    lines = []
    if any("{run}" in check.call for check in checks):
        lines.append(f"{EXAMPLE_RUN} is an example: write the number of your run.")
    if any("{run}" not in check.call for check in checks):
        lines.append(
            "df, rule, conditions and SCRIPT stand for your own bars, rule, rule in parts and "
            "script. The symbol and the numbers beside them are examples."
        )
    return lines


def find_check(text: str) -> Reading:
    """The best three calls for a worry in the owner's own words. No model is asked."""
    ready = shown()
    found = search(text, ready)
    if not found:
        head = f'No check fits "{cut(text, 60)}". These are the worries with a check:'
        return Reading("\n".join([head, *(f"- {check.words}" for check in ready)]), {"checks": []})
    lines = []
    for number, check in enumerate(found, start=1):
        lines += _block(number, [check], EXAMPLE_RUN, {})
    return Reading(
        "\n".join([*lines, *_examples(found)]), {"checks": [check.id for check in found]}
    )
