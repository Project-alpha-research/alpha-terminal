"""The text of `grow`: one start in full, then the same reading for two later starts.

Why it is apart from the sums: `grow` works out every figure and keeps it in `.data`; the lines here
only choose words and format numbers, so a changed sentence cannot change a figure.
"""

from __future__ import annotations

from alpha_terminal.reports.words import NOT_DEFINED
from alpha_terminal.text import table


def _money(value: float) -> str:
    return f"{value:,.2f}"


def _whole(value: float) -> str:
    """An amount as the owner gave it: 500, and 99.50 with its cents."""
    return _money(value).removesuffix(".00")


def _rate(value: float | None) -> str:
    # Rounded first, and 0 added: a rate a hair under 0 would else read "-0.00%".
    return NOT_DEFINED if value is None else f"{round(value, 2) + 0.0:.2f}%"


def _plan(start_with: float, monthly: float) -> str:
    parts = [f"{_whole(start_with)} dollars at the start"] if start_with else []
    if monthly:
        parts.append(f"{_whole(monthly)} dollars a month")
    return " and ".join(parts)


def _main_lines(data: dict) -> list[str]:
    now = data["reading"]
    rows = [["", "Value", "Return a year"]]
    name = "With dividends" if data["dividends"] else "Without dividends"
    rows.append([name, _money(now["value"]), _rate(now["per_year_pct"])])
    if now["without_dividends"]:
        plain = now["without_dividends"]
        rows.append(["Without dividends", _money(plain["value"]), _rate(plain["per_year_pct"])])
    if now["cash"]:
        kept = now["cash"]
        rows.append(["Kept in cash", _money(kept["value"]), _rate(kept["per_year_pct"])])
    pct = data["commission_pct"]
    cost = f"Commission {pct:g}% of each purchase, {_money(now['commission'])} dollars in all."
    paid = f"{_money(now['dividends'])} dollars" if data["dividends"] else "left out"
    lines = [
        f"{data['symbol']}, {now['from']} to {now['to']}: "
        f"{_plan(data['start_with'], data['monthly'])}, {_money(now['paid_in'])} dollars paid in.",
        table(rows),
        f"Dividends received: {paid}. " + (cost if pct else "Commission 0: not after costs."),
        f"Worst fall, with the payments taken out: {now['worst_fall_pct']:.2f}%.",
    ]
    if data["cash_problem"]:
        lines.append(f"The same money in cash is left out: {data['cash_problem']}")
    elif now["cash"]:
        lines.append("Cash earns the Fed funds rate, which a broker may not pay in full.")
    return lines


def _inflation_lines(data: dict) -> list[str]:
    now = data["reading"]
    if not data["after_inflation"]:
        return []
    real, problem = now["after_inflation"], data["inflation_problem"] or now["inflation_problem"]
    if real is None:
        return [f"After inflation is left out: {problem}"]
    return [
        f"In dollars of {now['to']} (consumer prices as published by then): "
        f"paid in {_money(real['paid_in'])}, value {_money(real['value'])}, "
        f"return a year after inflation {_rate(real['per_year_pct'])}."
    ]


def _later_lines(data: dict) -> list[str]:
    head = "One history of one name that exists today, chosen with hindsight. Taxes are left out."
    if not data["later"]:
        return [f"{head} The start day matters: these bars are too short for a later start."]
    rows = [["Start", "Paid in", "Value", "Return a year"]]
    rows[0] += ["After inflation"] if data["after_inflation"] else []
    for one in data["later"]:
        row = [one["from"], _money(one["paid_in"]), _money(one["value"])]
        row.append(_rate(one["per_year_pct"]))
        if data["after_inflation"]:
            row.append(_rate((one["after_inflation"] or {}).get("per_year_pct")))
        rows.append(row)
    return [f"{head} The start day matters:", table(rows)]


def text_of(data: dict, recorded: str) -> str:
    """The whole answer; `recorded` says which run it is, or that it is not recorded."""
    buys = "All cash buys at the open of its bar. Parts of a share are allowed"
    if data["dividends"]:
        buys += ", and each dividend buys more shares on its ex-date"
    return "\n".join(
        [
            *_main_lines(data),
            *_inflation_lines(data),
            f"{buys}.",
            *data["notes"],
            *_later_lines(data),
            recorded,
        ]
    )
