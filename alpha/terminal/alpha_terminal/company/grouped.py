"""Days of many companies in groups that are set side by side: figures, ledger row and text.

Why it is built this way: `after_report` and `big_moves` both sort days by facts that were known on
them, and read what followed over the stocks of the bars library. What a group is differs; the
pooling, the one ledger row for all groups and the way a long text gets shorter are the same, so
they live here once. `report_month` compares months and uses only the lines on what was left out.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from alpha_terminal.company.accepted import waiting_line
from alpha_terminal.company.many import Times
from alpha_terminal.engine.costs import cost_pct
from alpha_terminal.engine.repeats import settings_key
from alpha_terminal.engine.state import call
from alpha_terminal.research.bars_store import index
from alpha_terminal.setup_lab.many import pool_markets
from alpha_terminal.setup_lab.many_report import library_fault_lines
from alpha_terminal.setup_lab.report import costs_line, part_text, percent
from alpha_terminal.setup_lab.scan import EMPTY, SEED, library_look_key
from alpha_terminal.setup_lab.scan_report import skipped_text
from alpha_terminal.setup_lab.study import Rule, record
from alpha_terminal.text import MAX_TEXT, fit

NO_PARTS = "The earlier and recent parts are left out to keep this short; they are in .data."

# By group, then by company: the start of each bar that belongs to the group.
Chosen = Mapping[str, Mapping[str, Sequence[int]]]


def stocks_held(horizons: Sequence[int]) -> tuple[list[dict], str]:
    """The stocks of the bars library, or the sentence that says why there are no figures."""
    if not horizons or any(h < 1 for h in horizons):
        return [], "horizons must be one or more numbers of 1 or more."
    library = index()
    if not library:
        return [], EMPTY
    held = [row for row in library if row.get("asset_class") == "stock"]
    return (
        held,
        "" if held else "The bars library holds no stocks, and only companies file reports.",
    )


def count_of(number: int, word: str, words: str) -> str:
    return f"{number} {word if number == 1 else words}"


def times_lines(times: Times, word: str) -> list[str]:
    """How many companies wait for the times of their filings, and how long that takes."""
    if not times.waiting:
        return []
    who = count_of(len(times.waiting), "company waits and is", "companies wait and are")
    still = waiting_line(sum(times.waiting.values()), word)
    lines = [f"{who} not in the figures yet: {still}"]
    return [*lines, *([times.why] if times.why else [])]


def left_out_lines(no_results: int, no_bars: int) -> list[str]:
    """How many companies a study of reports could not use, and why."""
    lines = []
    if no_results:
        files = count_of(no_results, "company files", "companies file")
        lines.append(f"{files} no results as an 8-K with item 2.02, so its reports are unknown.")
    if no_bars:
        lines.append(f"The bars of {count_of(no_bars, 'company', 'companies')} could not be read.")
    return lines


def study_groups(
    kind: str,
    rows: list[dict],
    chosen: Chosen,
    horizons: Sequence[int],
    commission_pct: float | None,
) -> dict:
    """The figures of each group over these stocks, as one ledger row that counts every group.

    With no market read nothing was tried, so nothing is recorded.
    """
    with call("setup_many") as state:
        pct, source = cost_pct({"commission_pct": commission_pct})
    pools = {group: _pool(rows, days, horizons, pct) for group, days in chosen.items()}
    data = _data(pools, horizons, pct, source) | {"notes": list(state.notes)}
    data["last_day"] = max(row["last"] for row in index())
    if data["markets"]:
        looks = [pool["looks"] for pool in pools.values()]
        key = library_look_key(kind, [list(horizons), pct], looks)
        options = {"group": "stock", "name": kind.replace("_", " "), "horizons": list(horizons)}
        data["tries"] = data["markets"] * len(horizons) * len(chosen)
        same = settings_key(kind, horizons=horizons, commission_pct=pct)
        record("setup_many", data, data["tries"], options, key, settings_key=same)
    return data


def _pool(
    rows: list[dict], days: Mapping[str, Sequence[int]], horizons: Sequence[int], pct: float
) -> dict:
    def rule_for(symbol: str) -> Rule:
        return lambda df: df["ts"].isin(days[symbol])

    return pool_markets(rows, rule_for, warmup=0, horizons=horizons, pct=pct)


def _data(pools: dict[str, dict], horizons: Sequence[int], pct: float, source: str) -> dict:
    # Every pool reads the same companies, so the counts of the first one hold for all.
    first = next(iter(pools.values()))
    kept = ("markets", "bar_count", "bars_from", "bars_to")
    kept += ("short", "rule_errors", "bad_prices", "unreadable")
    return {key: first[key] for key in kept} | {
        "symbol": "library",
        "warmup": 0,
        "seed": SEED,
        "horizons": list(horizons),
        "commission_pct": pct,
        "commission_from": source,
        "faults": {kind: _faults(pools, kind) for kind in ("jump", "gap")},
        "groups": {
            group: pool["groups"]["stock"]["horizons"] if pool["markets"] else {}
            for group, pool in pools.items()
        },
        "markets_of": {group: pool["per_market"] for group, pool in pools.items()},
    }


def _faults(pools: dict[str, dict], kind: str) -> list[dict]:
    """Each market's fault once; the one on which a match was open, in whichever group it was."""
    found: dict[str, dict] = {}
    for pool in pools.values():
        for fault in pool["faults"][kind]:
            if fault.get("open_on") or fault["symbol"] not in found:
                found[fault["symbol"]] = fault
    return list(found.values())


def _row(horizon: int, row: dict, word: str, with_parts: bool) -> str:
    if not row["n"]:
        return f"  h={horizon} n=0"
    limits = f"no range, {'one block of days' if row['blocks'] < 2 else f'too few {word}'}"
    if row["range"]:
        limits = f"{percent(row['range'][0])} to {percent(row['range'][1])}"
    line = (
        f"  h={horizon} n={row['n']} in {row['markets']} mean {percent(row['mean'])} random "
        f"{percent(row['random_mean'])} diff {percent(row['diff'])} ({limits})"
    )
    if not with_parts:
        return line
    return f"{line} | {part_text(row['earlier'])} | {part_text(row['recent'])}"


def _table(data: dict, word: str, with_parts: bool) -> list[str]:
    return [
        line
        for group, rows in data["groups"].items()
        for line in (f"{group}:", *(_row(h, row, word, with_parts) for h, row in rows.items()))
    ]


def _tail(data: dict, about: Sequence[str], entry: str, with_names: bool) -> list[str]:
    skipped = skipped_text(data)
    costs = costs_line(data["commission_pct"], data["commission_from"])
    return [
        *([] if skipped == "none" else [f"Skipped: {skipped}."]),
        *library_fault_lines(data, with_names),
        *about,
        f"{costs} {entry}".rstrip(),
        f"Library's last day: {data['last_day']}. UTC days; stock lists hold survivors only.",
        *data["notes"],
        *(
            [
                data["repeat"].counted(
                    data["run_id"], f"Recorded as run {data['run_id']}, {data['tries']} tries."
                )
            ]
            if data["run_id"]
            else []
        ),
    ]


def groups_text(
    data: dict,
    *,
    word: str,
    intro: Sequence[str],
    counted: Sequence[str],
    about: Sequence[str],
    entry: str = "",
) -> str:
    """The whole text, or without the parts, then the names, and last without the last rows.

    `word` names the days, as in "Reports". `intro` stands above the table, `counted` (what was
    left out) and `about` (the sources) below it, and `entry` says more on the moment of the entry.
    """

    def head(parts: str) -> list[str]:
        return [
            *intro,
            f"h = bars after the entry; n = {word.lower()} in how many companies; diff = mean less "
            f"random dates of the same stocks, with its 95% range{parts}.",
        ]

    def tail(with_names: bool) -> list[str]:
        return [
            f"{word} on the same days are one event, so whole blocks of days are drawn again. "
            "A range that holds 0 cannot be told apart from random dates.",
            *counted,
            *_tail(data, about, entry, with_names),
        ]

    full = "\n".join(
        [*head(" | earlier diff | recent diff"), *_table(data, word.lower(), True), *tail(True)]
    )
    if len(full) < MAX_TEXT:
        return full
    rows = _table(data, word.lower(), False)
    short = "\n".join([*head(""), *rows, NO_PARTS, *tail(True)])
    if len(short) < MAX_TEXT:
        return short
    return fit(head(""), rows, [NO_PARTS, *tail(False)], left_out=_rows_left_out)


def _rows_left_out(count: int) -> str:
    return f"{count} more lines of the table are left out; they are in .data." if count else ""
