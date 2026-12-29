"""A whole family of the library on the long files, each idea beside holding the same market.

Why it is built this way: one idea on one market says little, and thirteen answers one after the
other are hard to read. So each pair of idea and market is one ordinary `long_test` run, with its
own ledger row and its own try, and this module only sets the figures in rows. The rows stand in
the order of the names and never by result, and an idea is never left out for being poor: when the
text would be too long, whole ideas leave from the end and are named. All figures stay in `.data`.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Sequence
from time import monotonic

import pandas as pd
from lse_terminal.backtest.contract import BacktestError

from alpha_terminal.engine.lookahead import suspected
from alpha_terminal.engine.script_errors import FAILURES
from alpha_terminal.engine.split import split_reading
from alpha_terminal.ideas.library import Record, load_records
from alpha_terminal.ideas.run import as_day, plain_names
from alpha_terminal.ideas.tried import IdeaNotesError, note_runs
from alpha_terminal.local_data import LocalDataError
from alpha_terminal.long_history import long_names
from alpha_terminal.long_test import LongRun, long_run
from alpha_terminal.reports.words import NOT_DEFINED
from alpha_terminal.text import MAX_TEXT, Reading, cut, day, first_names, fit

MAX_REASON = 160
YEAR = pd.Timedelta(days=366)
HEADER = (
    "market, return a year %, worst fall % | holding the same | "
    "earlier, recent return a year % | trades | random dates beaten"
)
WORDS = (
    "An idea that looks back a year is in cash for the first year; holding is not.",
    "Each is our version, not the creator's exact system.",
    "Names that exist today only.",
)


def _figures(run: LongRun) -> dict:
    """One market's row: the idea and holding, over the whole time and in its two parts."""
    stats = run.result.stats
    # Holding buys at the first open. So its first point is the money it began with, as the idea's
    # is, and its first part pays for the purchase too.
    (began, _), *later = run.held.equity_curve
    held, _ = split_reading([(began, run.result.initial_capital), *later], [])
    return {
        "ok": True,
        "run_id": stats["alphaRunId"],
        "repeat_of": stats.get("alphaRepeatOfRun", 0),
        "first": run.bars_from,
        "last": run.result.equity_curve[-1][0],
        "commission_pct": stats["alphaCostPct"],
        "trades": stats["totalTrades"],
        "random_beat": stats.get("alphaRandomBeatPct"),
        "return": stats.get("alphaReturnPerYearPct"),
        "fall": abs(stats["maxDrawdownPct"]),
        "hold_return": stats.get("alphaHoldReturnPerYearPct"),
        "hold_fall": abs(stats["alphaHoldMaxDrawdownPct"]),
        "earlier": stats["alphaEarlierReturnPerYearPct"],
        "recent": stats["alphaRecentReturnPerYearPct"],
        "hold_earlier": held["alphaEarlierReturnPerYearPct"],
        "hold_recent": held["alphaRecentReturnPerYearPct"],
        "lookahead_flags": suspected(stats),
        "fills_outside": stats.get("alphaFillsOutsideBar", 0),
        "jumps": stats.get("alphaDataJumps", 0),
        "gaps": stats.get("alphaDataGaps", 0),
        "no_rate": run.no_rate,
    }


def _measure(record: Record, symbol: str, start: str | None) -> dict:
    """The row of one pair; a test that cannot run is its sentence, and the others go on."""
    try:
        made = _figures(long_run(record.run.code, symbol, start=start))
    except (BacktestError, LocalDataError) as error:
        made = {"ok": False, "reason": cut(error, MAX_REASON)}
    except FAILURES as error:
        # The engine writes a row only for its own error above.
        why = f"{type(error).__name__}: {error}"
        if isinstance(error, SystemExit):
            why = "the script stopped itself with sys.exit()."
        said = f"The test could not run, and is not recorded: {why}"
        made = {"ok": False, "reason": cut(said, MAX_REASON)}
    return {"idea": record.id, "market": symbol, **made}


# --- what runs -------------------------------------------------------------------------------


def _with_scripts() -> list[Record]:
    return [r for r in load_records() if r.run is not None and r.run.run_with == "sweep"]


def _families(records: Iterable[Record]) -> str:
    return ", ".join(sorted({r.run.family for r in records if r.run.family}))


def _asked(symbols: str | Sequence[str] | None) -> list[str]:
    return plain_names([symbols] if isinstance(symbols, str) else symbols or [])


def _pairs(
    records: Sequence[Record], symbols: Sequence[str]
) -> tuple[list[tuple[Record, str]], list[str], list[str]]:
    """The pairs to run, the markets without a long file, and the ideas that have none left."""
    held = set(long_names())
    pairs, missing, without = [], [], []
    for record in records:
        markets = symbols or record.run.markets
        here = [m for m in markets if m in held]
        missing += [m for m in markets if m not in held]
        pairs += [(record, market) for market in here]
        if not here:
            without.append(record.id)
    return pairs, list(dict.fromkeys(missing)), without


# --- the text --------------------------------------------------------------------------------


def _signed(value: float | None) -> str:
    if value is None:
        return NOT_DEFINED
    return f"{value:+.1f}".replace("-0.0", "+0.0")


def _fall(value: float) -> str:
    shown = f"{value:.0f}"
    return shown if shown == "0" else f"-{shown}"


def _random_words(beat: float | None, named: bool) -> str:
    if beat is None:
        return "random dates: none" if named else "none"
    return f"beat {beat:.0f}% of random dates" if named else f"{beat:.0f}%"


def _market_line(row: dict, named: bool) -> str:
    if not row["ok"]:
        return f"{row['market']}: {row['reason']}"
    flag = " look-ahead suspected" if row["lookahead_flags"] else ""
    flag += " fills outside their bar" if row["fills_outside"] else ""
    counts = {"price jump": row["jumps"], "gap": row["gaps"]}
    faults = [f"{n} {word}{'' if n == 1 else 's'}" for word, n in counts.items() if n]
    flag += f" {', '.join(faults)}" if faults else ""
    return (
        f"{row['market']} {_signed(row['return'])} {_fall(row['fall'])}|"
        f"{_signed(row['hold_return'])} {_fall(row['hold_fall'])}|"
        f"{_signed(row['earlier'])} {_signed(row['recent'])}|{row['trades']}{flag}|"
        f"{_random_words(row['random_beat'], named)}"
    )


def less_holding(rows: Sequence[dict]) -> dict:
    """The middle over the markets of (return a year less holding), and the smaller falls."""
    return {
        **{
            part: statistics.median(row[part] - row[f"hold_{part}"] for row in rows)
            for part in ("earlier", "recent")
        },
        "smaller_falls": sum(row["fall"] < row["hold_fall"] for row in rows),
        "markets": len(rows),
    }


def _idea_lines(idea: str, rows: Sequence[dict], named: bool) -> list[str]:
    """The lines of one idea; `named` says in words what its numbers are."""
    good = [row for row in rows if row["ok"]]
    head = f"{idea}:"
    if len(good) > 1:
        middle = less_holding(good)
        earlier, recent = _signed(middle["earlier"]), _signed(middle["recent"])
        less = f"less holding {earlier}, {recent}"
        if named:
            less = f"less holding, middle of the markets: earlier {earlier}, recent {recent}"
        head += f" {less}; smaller fall {middle['smaller_falls']}/{middle['markets']}"
    return [head, *(_market_line(row, named) for row in rows)]


def _late_starts(good: Sequence[dict], start: str | None) -> list[str]:
    """The markets whose bars begin more than a year after `start`, each with its month."""
    if start is None:
        return []
    first = {row["market"]: pd.Timestamp(row["first"], unit="s") for row in good}
    asked = pd.Timestamp(start)
    late = [f"{m} from {at:%Y-%m}" for m, at in first.items() if at - asked > YEAR]
    return [f"Later start: {', '.join(late)}."] if late else []


def _first_line(family: str, good: Sequence[dict]) -> str:
    if not good:
        return f"Family {family}."
    pct = good[0]["commission_pct"]
    cost = f"commission {pct:g}% a side" if pct else "commission 0, not after costs"
    first, last = min(row["first"] for row in good), max(row["last"] for row in good)
    return (
        f"Family {family}, {cost}, with dividends and interest on idle cash, "
        f"{day(first)} to {day(last)}."
    )


def _no_rate_line(good: Sequence[dict]) -> list[str]:
    found = {row["market"]: row["no_rate"] for row in good if row["no_rate"]}
    named = ", ".join(f"{market} ({count})" for market, count in found.items())
    line = f"Bars without a known Fed funds rate, where idle cash earns nothing: {named}."
    return [line] if found else []


def _ends(rows: Sequence[dict], start: str | None, more: Sequence[str]) -> list[str]:
    good = [row for row in rows if row["ok"]]
    lost = sum(not row["run_id"] for row in good)
    before = [
        f"{row['idea']} {row['market']} (run {row['repeat_of']})"
        for row in good
        if row.get("repeat_of")
    ]
    count = "1 test."
    if len(good) != 1:
        count = (
            f"{len(good)} tests: the best is partly luck, and the markets move together, "
            "so the rows are not separate proofs."
        )
    return [
        *_late_starts(good, start),
        *more,
        *_no_rate_line(good),
        *([f"{lost} of the tests NOT RECORDED in the run ledger."] if lost else []),
        *([f"Made before with the same settings: {first_names(before)}."] if before else []),
        count,
        *WORDS,
    ]


def _call(family: str, ideas: Sequence[str], symbols: Sequence[str], start: str | None) -> str:
    def listed(names: Sequence[str]) -> str:
        return ", ".join(f'"{name}"' for name in names)

    markets = f", symbols=[{listed(symbols)}]" if symbols else ""
    since = "" if start is None else f', start="{start}"'
    return f'idea_table("{family}", ideas=[{listed(ideas)}]{markets}{since})'


def _render(
    family: str,
    rows: Sequence[dict],
    symbols: Sequence[str],
    start: str | None,
    more: Sequence[str],
) -> str:
    """Whole ideas leave from the end when the text is too long, never a poor one from between.

    Each idea names its two numbers less holding and its share of random dates beaten. When that
    does not fit, only the first idea that has the two numbers does, so that the words push out as
    few ideas as they can.
    """
    ideas = list(dict.fromkeys(row["idea"] for row in rows))

    tested = [row["idea"] for row in rows if row["ok"]]
    first = [idea for idea in ideas if tested.count(idea) > 1][:1]

    def draw(shown: Sequence[str], named: Sequence[str] = first) -> list[str]:
        return [
            line
            for idea in shown
            for line in _idea_lines(
                idea, [row for row in rows if row["idea"] == idea], idea in named
            )
        ]

    def left_out(count: int) -> str:
        if not count:
            return ""
        return (
            f"Not shown, for room: {_call(family, ideas[-count:], symbols, start)}. It "
            "tests them again; the same test on the same bars is one try."
        )

    head = [_first_line(family, [row for row in rows if row["ok"]]), HEADER]
    tail = _ends(rows, start, more)
    whole = "\n".join([*head, *draw(ideas, ideas), *tail])
    if len(whole) < MAX_TEXT:
        return whole
    return fit(head, ideas, tail, left_out=left_out, draw=draw)


# --- the call --------------------------------------------------------------------------------


def _note(rows: Sequence[dict]) -> list[str]:
    """Write the run numbers under their ideas, with the function that `run_idea` uses."""
    try:
        for idea in dict.fromkeys(row["idea"] for row in rows):
            runs = [r["run_id"] for r in rows if r["idea"] == idea and r["ok"] and r["run_id"]]
            if runs:
                note_runs(idea, runs)
    except IdeaNotesError as error:
        return [f"These runs were not all noted as tried. {error}"]
    return []


def _left_line(left: Sequence[tuple[str, str]]) -> str:
    markets: dict[str, list[str]] = {}
    for idea, market in left:
        markets.setdefault(idea, []).append(market)
    names = "; ".join(f"{idea} on {', '.join(found)}" for idea, found in markets.items())
    return f"The time was used up. Not tested: {names}."


def _nothing(sentence: str) -> Reading:
    return Reading(sentence, {"rows": [], "left": []})


def idea_table(
    family: str,
    symbols: str | Sequence[str] | None = None,
    *,
    ideas: Sequence[str] | None = None,
    start: str | None = None,
    seconds: float = 540,
) -> Reading:
    """Run every script of a family on the long files, each beside holding the same market.

    "Run the trend ideas on my funds since 1998." is
    `print(idea_table("trend", start="1998-01-01"))`. `symbols` takes the place of each idea's own
    markets, and `ideas` keeps the ids it names. The reading stops after the running pair when
    `seconds` are used up and says what is left. `data["rows"]` holds every figure.
    """
    began = monotonic()
    records = _with_scripts()
    of_family = [r for r in records if r.run.family == family]
    if not of_family:
        return _nothing(f'No family "{family}" has scripts. Families: {_families(records)}.')
    since = None if start is None else as_day(start)
    if start is not None and since is None:
        return _nothing(f'start= takes a day such as "1998-01-01", not {start!r}.')
    asked = [ideas] if isinstance(ideas, str) else ideas
    chosen = [r for r in of_family if asked is None or r.id in asked]
    markets = _asked(symbols)
    pairs, missing, without = _pairs(chosen, markets)
    if markets:  # the caller's names are what is not there, so no idea is to blame
        without = []
    more = [
        *([f"Not in the long files: {', '.join(missing)}."] if missing else []),
        *([f"{', '.join(without)}: not in the long files: use run_idea."] if without else []),
    ]
    unknown = [i for i in asked or [] if i not in {r.id for r in of_family}]
    if unknown:
        more.append(f"No script of the family {family}: {', '.join(unknown)}.")
    if not pairs:
        return _nothing(" ".join(more) or "No idea was named.")
    rows: list[dict] = []
    for record, market in pairs:
        if monotonic() - began >= seconds:
            break
        rows.append(_measure(record, market, since))
    left = [(record.id, market) for record, market in pairs[len(rows) :]]
    if not rows:
        return Reading(
            f"No time was left for a test. Give idea_table more than {seconds:g} seconds.",
            {"rows": [], "left": left},
        )
    if left:
        more.append(_left_line(left))
    more += _note(rows)
    return Reading(_render(family, rows, markets, since, more), {"rows": rows, "left": left})
