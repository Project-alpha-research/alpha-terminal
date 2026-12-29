"""The text of a ranking, short enough for the assistant to quote whole. It only formats."""

from __future__ import annotations

from alpha_terminal.engine.data_flags import fault_lines
from alpha_terminal.research.universe import UNIVERSE_NOTE
from alpha_terminal.text import day, fit

SHOWN = 10
OWN_LIST = "PANEL:list"  # the ledger's market of a list that the caller chose
OWN_LIST_NOTE = "The markets are your own list; stocks, funds and coins are survivors only."
ROWS = (
    ("rank_corr", "rank correlation"),
    ("top", "top third"),
    ("bottom", "bottom third"),
    ("all", "all equally"),
    ("top_less_all", "top less all"),
    ("top_less_bottom", "top less bottom (both sides pay)"),
)


def show(name: str, value: float) -> str:
    return f"{value:+.3f}" if name == "rank_corr" else f"{value * 100:+.2f}%"


def _row(name: str, words: str, data: dict) -> str:
    real, dealt = data["real"][name], [show(name, v) for v in sorted(data["shuffled"][name])]
    span = real["range"]
    shown = "no range" if span is None else f"{show(name, span[0])} to {show(name, span[1])}"
    return (
        f"{words}: {show(name, real['mean'])} ({shown}) | "
        f"earlier {show(name, real['earlier'])} | recent {show(name, real['recent'])} | "
        f"shuffled {dealt[0]} to {dealt[-1]}"
    )


def _joined(names: list[str], scores: dict[str, float]) -> str:
    text = names[0]
    for before, name in zip(names, names[1:], strict=False):
        text += (" = " if scores[before] == scores[name] else ", ") + name
    return text


def _ends(data: dict) -> str:
    """Both ends of today's list, with a "=" between markets that got the same score.

    A model that stops early gives few different scores. Without the sign, and without the count of
    those that did not fit, equal scores in the order of their names would read as a ranking.
    """
    ranking, scores = data["ranking"], data["today_scores"]
    shown = max(1, min(SHOWN, len(ranking) // 2))
    start = f"Ranking on {day(data['bars_to'])}: {len(ranking)} markets, "
    different = len({scores[name] for name in ranking})
    if different == 1:
        return f"{start}all with the same score, so there is no order today."

    def beyond(name: str, rest: list[str]) -> str:
        same = sum(scores[other] == scores[name] for other in rest)
        return f" (and {same} more with the score of {name})" if same else ""

    top, low = ranking[:shown], ranking[-shown:]
    return (
        f'{start}{different} different scores ("=" joins equal ones). '
        f"Highest: {_joined(top, scores)}{beyond(top[-1], ranking[shown:])}. "
        f"Lowest: {_joined(low, scores)}{beyond(low[0], ranking[:-shown])}."
    )


def left_out(count: int) -> str:
    if not count:
        return ""
    return f"{count} more note{' is' if count == 1 else 's are'} in .data['notes']."


def library_line(title: str, data: dict) -> str:
    note = OWN_LIST_NOTE if data["market"] == OWN_LIST else UNIVERSE_NOTE
    return (
        f"{title}: {len(data['symbols'])} markets, daily bars {day(data['bars_from'])} to "
        f"{day(data['bars_to'])} ({data['bar_count']} days). UTC days. {note}"
    )


def costs_line(data: dict) -> str:
    """The days that were read, when a position begins and ends, and what it costs."""
    pct = data["commission_pct"]
    source = "default" if data["commission_from"] == "default" else "as sent"
    costs = f"{pct:.2f}% a side ({source})" + ("" if pct > 0 else ", not after costs")
    return (
        f"Read on {data['read_days']} unseen days, {day(data['read_from'])} to "
        f"{day(data['read_to'])}. Entry: next day's open; exit: the open {data['horizon']} days "
        f"later. Costs: {costs}, on what changes hands."
    )


def render(data: dict) -> str:
    h = data["horizon"]
    deals = len(data["shuffled"]["top"])
    head = [
        library_line("Rank markets", data),
        f"Model: LightGBM on Qlib's 158 Alpha158 features. It learns which markets do better over "
        f"the {h} days after the next open. One fit a year, only on the days before that year, "
        f"with {h + 1} days left out on each side of the days that stop the fit.",
        costs_line(data),
        f"Mean per {h} days (95% range of the mean) | earlier part | last third of the time | "
        f"lowest and highest of {deals} models with shuffled labels. With nothing to find, the "
        f"model still falls outside those {deals} about {2 / (deals + 1):.0%} of the time.",
        *(_row(name, words, data) for name, words in ROWS),
        "Rank correlation by year: "
        + ", ".join(f"{year} {value:+.3f}" for year, value in data["by_year"].items())
        + ".",
        _ends(data),
        *fault_lines(data["faults"], len(data["symbols"])),
        *([data["contracts"]] if data["contracts"] else []),
    ]
    return fit(head, data["notes"], [data["recorded"]], left_out=left_out)
