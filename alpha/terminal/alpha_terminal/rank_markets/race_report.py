"""The text of a model race, short enough for the assistant to quote whole. It only formats."""

from __future__ import annotations

from alpha_terminal.engine.data_flags import fault_lines
from alpha_terminal.rank_markets.report import costs_line, left_out, library_line, show
from alpha_terminal.text import fit, table

MOMENTUM = "momentum"
MODEL_NAMES = {
    MOMENTUM: "Momentum",
    "linear": "Linear",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
    "neural": "Small network",
}
USED = 3  # families named a model
OUT_OF_TIME = "the time was used up"  # the lab program's own words


def _with_range(name: str, one: dict) -> str:
    span = one["range"]
    shown = "no range" if span is None else f"{show(name, span[0])} to {show(name, span[1])}"
    return f"{show(name, one['mean'])} ({shown})"


def _parts(name: str, one: dict) -> str:
    return f"{show(name, one['earlier'])}, {show(name, one['recent'])}"


def _table(lines: dict[str, dict]) -> str:
    rows = [["", "rank corr (95% range)", "earlier, recent", "shuffled",
             "top third less all (95% range)", "earlier, recent"]]  # fmt: skip
    for name, one in lines.items():
        corr, top = one["rank_corr"], one["top_less_all"]
        rows.append(
            [
                MODEL_NAMES[name],
                _with_range("rank_corr", corr),
                _parts("rank_corr", corr),
                show("rank_corr", one["shuffled"]),
                _with_range("top_less_all", top),
                _parts("top_less_all", top),
            ]
        )
    return table(rows)


def _holds_zero(span: tuple[float, float]) -> bool:
    return span[0] <= 0 <= span[1]


def _difference(name: str, one: dict) -> str:
    span = one["range"]
    if span is None:
        said = "too few days to tell"
    elif _holds_zero(span):
        said = "cannot be told apart"
    else:
        said = "above" if span[0] > 0 else "below"
    return f"{MODEL_NAMES[name]} less momentum: {_with_range('rank_corr', one)}: {said}."


def _used(name: str, one: dict) -> str:
    span = one["rank_corr"]["range"]
    if span is not None and _holds_zero(span):
        return f"{MODEL_NAMES[name]}: It found nothing, so what it used says nothing."
    most = sorted(one["families"].items(), key=lambda item: -item[1])[:USED]
    return f"{MODEL_NAMES[name]} used: {', '.join(f'{k} {v:.3f}' for k, v in most)}."


def _missing(missing: dict[str, str]) -> list[str]:
    if not missing:
        return []
    said = [
        f"{MODEL_NAMES[name]} ({why}{'; ask for it alone' if why == OUT_OF_TIME else ''})"
        for name, why in missing.items()
    ]
    return [f"Not run: {', '.join(said)}."]


def _models_part(data: dict) -> list[str]:
    ran = {name: one for name, one in data["lines"].items() if name != MOMENTUM}
    if not ran:
        return ["No model ran, so momentum stands alone."]
    return [
        *(_difference(name, one) for name, one in data["differences"].items()),
        f"The best of {len(data['lines'])} lines is partly luck.",
        "What each used: rank correlation lost when one family of inputs is mixed among the "
        "markets of the same unseen day. Families, because single inputs that say the same thing "
        "share their weight.",
        *(_used(name, one) for name, one in ran.items()),
    ]


def render_race(data: dict) -> str:
    h, days_out = data["horizon"], data["left_out_days"]
    head = [
        library_line("Model race", data),
        "Momentum: close 21 bars ago / close 252 bars ago - 1; it learns nothing. The models learn "
        f"the {h} days after the next open from Qlib's 158 features, one fit a year on the days "
        f"before it, {h + 1} days left out on each side of the days that stop the fit.",
        costs_line(data),
        f"Mean per {h} days, every line on the same days and markets. Recent: the last "
        "third of the time. Shuffled: the rank correlation of a twin that was given another "
        "market's outcomes (momentum: scores).",
        _table(data["lines"]),
        *_missing(data["missing"]),
        *_models_part(data),
        *fault_lines(data["faults"], len(data["symbols"])),
        *([data["contracts"]] if data["contracts"] else []),
    ]
    if days_out:
        head.append(f"{days_out} days are left out for every line, because one line had no scores.")
    tail = ["For today's list run rank_markets().", data["recorded"]]
    return fit(head, data["notes"], tail, left_out=left_out)
