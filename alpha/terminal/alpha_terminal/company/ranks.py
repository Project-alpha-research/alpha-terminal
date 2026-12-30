"""Do cheap, good, growing or strong companies do better? Ranks of the library by filed numbers.

For the question "Do cheap stocks with good numbers beat the rest?":

    from alpha_terminal.company.ranks import rank_companies; print(rank_companies("value"))
    print(rank_companies("nine parts"))

Why it is built this way: `ranking` turns the filed numbers into a factor and `panel_test` does the
rest, so there is no second engine. The factor cuts the numbers at the last day of the panel it is
given. `panel_test` runs it again on shorter panels, so a factor that reads later filings shows.
Every idea ranks the same companies, those whose numbers were read, so that the ideas compare.

Sources. Value: Fama and French 1992 (Journal of Finance 47). The nine parts: Piotroski 2000
(Journal of Accounting Research 38), who used them inside the cheapest fifth of all US stocks.
Strength: Jegadeesh and Titman 1993 (Journal of Finance 48). Growth together with strength is a
common trading idea; we know no single paper for our form. Our list holds about 300 large stocks
that still exist, which helps value most: a cheap company that failed is not in it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import pandas as pd

from alpha_terminal.company.many import Left, facts_of
from alpha_terminal.company.numbers import PARTS, history, on_days
from alpha_terminal.company.numbers_report import screener_values
from alpha_terminal.engine import trials
from alpha_terminal.engine.marks import ranking_answers
from alpha_terminal.markets.bars import DAY_DEFINITION
from alpha_terminal.research.panel_report import class_sentences, counted_line
from alpha_terminal.research.panel_rows import error_row, ledger_rows, record_result
from alpha_terminal.research.panel_stats import forward_returns, rebalance_rows, split_tables
from alpha_terminal.research.panel_test import (
    PanelTestError,
    call_facts,
    check_arguments,
    panel_test,
    part_of,
    read_panel,
    values_key,
)
from alpha_terminal.setup_lab.blocks import block_days, mean_range
from alpha_terminal.setup_lab.report import percent
from alpha_terminal.text import Reading, alike, fit, table

RULES = {
    "value": "own capital / (close x shares); own capital of 0 or less has no value",
    "quality": "parts of the F-score with yes / parts known, from 7 known parts on. Many tie, so "
    "the day's rank of value (0 to 1) / 1,000 is added: among equals the cheaper one stands first, "
    "and a company without a value counts as rank 0",
    "growth": "sales of the last twelve months / those of the twelve months a year before, less 1",
    "strength": "close 21 days ago / close 252 days ago, less 1",
}
IDEAS = {
    **{name: (name,) for name in RULES},
    "value and quality": ("value", "quality"),
    "growth and strength": ("growth", "strength"),
    "all four": tuple(RULES),
}
NINE = "nine parts"
SCORE = "score"  # the tenth look
LEAST_READ = 40  # `panel_test` needs 20 markets on a day, and not each company has each figure
LEAST_PARTS = 7
GAP = 5  # the panel's days are those of all markets, so one market can lack a few
NEAR, FAR = 21, 252
TAIL = FAR + GAP + 1  # the days that the newest day of a factor needs
APART = 1.5
SHOWN = 5
FIGURES = ("equity", "shares", "f_score", "f_known", "revenue", "revenue_before")
FROM_FILING = (
    "Ranks use each figure from the US business morning after its filing day. "
    "Corrections count in the same way."
)
BANKS = "Banks have few of the nine parts: they report no current assets and no cost of sales."
Rows = Mapping[str, pd.DataFrame]


def rank_companies(idea: str, horizon: int = 20, seconds: float = 400) -> Reading:
    """Whether the companies that stand high by `idea` did better in the next `horizon` days.

    For the question "Do cheap stocks with good numbers beat the rest?". The ideas are those of
    `IDEAS` and "nine parts". `seconds` limits the reading of filings only, so give `run_python` a
    timeout of 600. A first reading of 300 companies needs two or three calls; each goes on where
    the last one stopped.
    """
    name = alike(str(idea))
    if name not in (*IDEAS, NINE):
        return _only(f'There is no idea "{idea}"; the ideas are {", ".join((*IDEAS, NINE))}.')
    try:
        check_arguments(None, name, horizon, None)
    except PanelTestError as error:
        return _only(str(error))
    panel = read_panel("stock")
    symbols = list(panel.close.columns)
    if not symbols:
        return _only("The bars library holds no stocks yet. Run alpha-terminal scan to fill it.")
    facts, unknown, left = facts_of(symbols, seconds)
    said = _read_line(len(facts), unknown, left)
    if len(facts) < LEAST_READ:
        return _only(f"{said}\n{_go_on(left)}")
    rows = {symbol: history(told) for symbol, told in facts.items()}
    if name == NINE:
        return _nine_parts(panel, rows, horizon, said)
    return _ranked(name, panel, rows, horizon, said)


def ranking(idea: str, rows: Rows) -> Callable[[object], pd.DataFrame]:
    """The factor of `idea` for `panel_test`; `rows` holds the `history` of each company."""
    parts = IDEAS[idea]

    def factor(panel: object) -> pd.DataFrame:
        found = _parts(panel, rows)
        if len(parts) == 1:
            return found[parts[0]]
        # A sum with a missing part is missing, so a company that lacks one is left out.
        return sum(found[part].rank(axis=1, pct=True) for part in parts) / len(parts)

    return factor


def _on_panel(panel: object, rows: Rows, figures: Sequence[str]) -> dict[str, pd.DataFrame]:
    """Each figure as it counted on each day of the panel, days down and companies across."""
    days = panel.close.index
    seen = {
        symbol: on_days(rows[symbol].loc[: days[-1], list(figures)], days)
        for symbol in panel.close.columns
        if symbol in rows
    }
    return {
        figure: pd.DataFrame({s: told[figure] for s, told in seen.items()}, days, dtype=float)
        for figure in figures
    }


def _parts(panel: object, rows: Rows) -> dict[str, pd.DataFrame]:
    """The four numbers of `RULES`."""
    told = _on_panel(panel, rows, FIGURES)
    equity, shares, known = told["equity"], told["shares"], told["f_known"]
    close = panel.close[equity.columns].ffill(limit=GAP)
    before = told["revenue_before"]
    value = equity.where(equity > 0) / (close * shares.where(shares > 0))
    cheaper = value.rank(axis=1, pct=True).fillna(0) / 1000
    return {
        "value": value,
        "quality": (told["f_score"] / known).where(known >= LEAST_PARTS) + cheaper,
        "growth": told["revenue"] / before.where(before > 0) - 1,
        "strength": close.shift(NEAR) / close.shift(FAR) - 1,
    }


def _only(text: str) -> Reading:
    """An answer without a test."""
    return Reading(text, {})


def _read_line(found: int, unknown: Sequence[str], left: Left) -> str:
    said = f"{found} of {found + len(unknown) + left} companies read, {len(unknown)} unknown."
    if left:
        said += " Ask again for the rest."
    return f"{said} {left.why}" if left.why else said


def _go_on(left: Left) -> str:
    needed = f"A ranking needs {LEAST_READ} companies, so nothing was tested."
    if left:
        return f"{needed} Ask the same question again: what was read is kept for 30 days."
    return f"{needed} Run alpha-terminal scan, so that the bars library holds more stocks."


def _survivors(panel: object) -> str:
    return (
        f"The list holds {len(panel.close.columns)} large stocks that still exist. That helps "
        "value most: a cheap company that failed is not in it."
    )


def _rule(idea: str) -> str:
    parts = IDEAS[idea]
    rules = "; ".join(f"{part} = {RULES[part]}" for part in parts)
    if len(parts) == 1:
        return f"Rank of companies by {rules}."
    return (
        f"Rank of companies by {idea}: the mean of their ranks on the day; a company that lacks "
        f"one part is left out. {rules[0].upper()}{rules[1:]}."
    )


def _ranked(idea: str, panel: object, rows: Rows, horizon: int, said: str) -> Reading:
    factor, rule = ranking(idea, rows), _rule(idea)
    tail = part_of(panel, slice(panel.close.index[-TAIL:][0], None))
    with_value = int(factor(tail).iloc[-1].count())
    found = panel_test(
        factor, name=idea, horizon=horizon, asset_class="stock", panel=panel, source=rule
    )
    head = [
        rule,
        said,
        f"On the newest day, {panel.close.index[-1]:%Y-%m-%d}, {with_value} of the {len(rows)} "
        f"companies read have a value; {len(rows) - with_value} left out, because a figure is "
        "missing, too old or not above 0.",
        BANKS,
        _survivors(panel),
        found["text"],
        FROM_FILING,
    ]
    # Growth and strength use no market value, so there is nothing to check.
    apart = _apart(tail, rows) if {"value", "quality"} & set(IDEAS[idea]) else []
    text = fit(head, apart[:SHOWN], [], left_out=lambda count: "", draw=_check_lines)
    return Reading(text, {**found, "apart": apart})


def _apart(panel: object, rows: Rows) -> list[str]:
    """The companies whose newest market value is far from the screener's, the farthest first."""
    theirs = screener_values()
    shares = _on_panel(panel, rows, ("shares",))["shares"]
    ours = (panel.close[shares.columns].ffill(limit=GAP) * shares).iloc[-1]
    times = {s: ours[s] / theirs[s] for s in ours.index if ours[s] > 0 and theirs.get(s)}
    size = {s: max(ratio, 1 / ratio) for s, ratio in times.items()}
    return sorted((s for s in size if size[s] > APART), key=lambda s: -size[s])


def _check_lines(symbols: Sequence[str]) -> list[str]:
    if not symbols:
        return []
    return [
        f"Market value more than {APART} times larger or smaller than in LSE's screener: "
        f"{', '.join(symbols)}. Check these: a split since the last report makes the value wrong "
        "until the next one. They stay in."
    ]


def _nine_parts(panel: object, rows: Rows, horizon: int, said: str) -> Reading:
    """Each part alone, and then many against few of them: yes less no, on the same days."""
    told = _on_panel(panel, rows, (*PARTS, "f_score", "f_known"))
    whole = told["f_known"].eq(len(PARTS))
    sides = {part: (told[part].eq(1), told[part].eq(0)) for part in PARTS}
    sides[SCORE] = (whole & told["f_score"].ge(8), whole & told["f_score"].le(2))
    days = rebalance_rows(told["f_known"], horizon)
    returns = forward_returns(panel.open, horizon)[whole.columns].iloc[days]
    looks = {name: _yes_less_no(returns, *both) for name, both in sides.items()}
    differences = pd.DataFrame({name: look["diff"] for name, look in looks.items()})
    earlier, recent, split = split_tables(differences)
    seconds = (returns.index - pd.Timestamp(0)) // pd.Timedelta(seconds=1)
    figures = {}
    for name, look in looks.items():
        used = look["diff"].notna().to_numpy()
        diff = look["diff"][used]
        limits, _ = mean_range(
            seconds[used], diff.to_numpy(), block_days(horizon), f"{NINE}|{name}|{horizon}"
        )
        figures[name] = {
            "diff": _mean(diff),
            "range": limits,
            "days": len(diff),
            "above": _mean(diff > 0),
            "yes": _mean(look["yes"][used]),
            "no": _mean(look["no"][used]),
            "earlier": _mean(earlier[name].dropna()),
            "recent": _mean(recent[name].dropna()),
        }
    call = call_facts(panel, None, NINE, horizon, "stock", NINE)
    call |= {"variants": len(looks)}
    values = [told[figure] for figure in (*PARTS, "f_score")]
    data = {"parts": figures, "table": differences, "companies": len(rows)}
    data["first_day"] = f"{returns.index[0]:%Y-%m-%d}" if len(returns) else ""
    data["split"] = "" if split is None else f"{split:%Y-%m-%d}"
    notes: list[str] = []
    data["run_id"], data["tries"] = _record(call, values, differences, notes)
    return Reading(_nine_text(call, data, [*notes, said], _survivors(panel)), data)


def _yes_less_no(returns: pd.DataFrame, yes: pd.DataFrame, no: pd.DataFrame) -> pd.DataFrame:
    """On each day the mean return of both sides apart; no difference when one side is empty."""
    first, second = returns.where(yes), returns.where(no)
    apart = first.mean(axis=1) - second.mean(axis=1)
    return pd.DataFrame({"diff": apart, "yes": first.count(axis=1), "no": second.count(axis=1)})


def _mean(values: pd.Series) -> float | None:
    return float(values.mean()) if len(values) else None


def _record(
    call: dict, values: list[pd.DataFrame], differences: pd.DataFrame, notes: list[str]
) -> tuple[int, int]:
    """The one row of the ten looks: its number, and the tries at these markets so far."""
    options = {"params": {"horizon": call["horizon"]}, "commission_pct": 0.0}
    code = trials.look_key(call["script_hash"], [call["data_hash"]], options)
    call["look_key"] = values_key(code, *values)
    call["answers"] = ranking_answers(*values)
    spread = differences.std()
    # Equal differences leave rounding dust and no spread to divide by.
    sharpes = (differences.mean() / spread)[spread > 1e-12]
    so_far = trials.earlier_looks(ledger_rows(), call["market"], call["look_key"])[0]
    so_far += call["variants"]
    shown = {key: call[key] for key in ("name", "horizon", "asset_class")}
    paid = {"on": False, "pct": 0.0, "from": "caller", "total": None}
    row = {
        **error_row("panel", call, shown | {"commission_pct": 0.0}, paid),
        "variants": call["variants"],
        "variant_sharpes": sharpes.tolist(),
        "readings": {"alphaTrialCount": so_far},
        "labels": ["costs-off"],
    }
    run_id, call["repeat"] = record_result(row, notes)
    return run_id, so_far


def _nine_text(call: dict, data: dict, notes: Sequence[str], survivors: str) -> str:
    horizon, split = call["horizon"], data["split"]
    lines = [("", "yes less no", "95% range", "days", "above 0", "yes", "no", "earlier", "recent")]
    for name, look in data["parts"].items():
        limits = " to ".join(percent(end) for end in look["range"]) if look["range"] else "none"
        count = [f"{look[side] or 0:.0f}" for side in ("yes", "no")]
        above = "none" if look["above"] is None else f"{look['above']:.0%}"
        parts = [percent(look[part]) for part in ("earlier", "recent")]
        words = PARTS.get(name, "8 or 9 yes, against 2 or less")
        lines.append((words, percent(look["diff"]), limits, str(look["days"]), above, *count))
        lines[-1] += tuple(parts)
    since = f" Recent: from {split} on." if split else ""
    return "\n".join(
        [
            f"The nine parts of the F-score (Piotroski 2000): mean return over {horizon} UTC days "
            f"of the companies with yes less that of those with no, on one day in {horizon}, entry "
            f"at the next open, {data['first_day'] or call['first']} to {call['last']}. Before "
            "costs: commission 0, so not after costs.",
            *notes,
            table(lines),
            "The last line holds only companies with all nine parts known. yes and no: the mean "
            "number of companies on each side; a day counts when both sides hold one. The range "
            f"draws whole blocks of weeks again.{since}",
            "Ten looks at once: the best of ten is high by luck alone.",
            BANKS,
            " ".join([*class_sentences(call), DAY_DEFINITION]),
            survivors,
            FROM_FILING,
            counted_line(call, data["run_id"], data["tries"]),
        ]
    )
